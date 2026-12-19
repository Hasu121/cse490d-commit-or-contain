"""Session 3.5: Selection-Bias Calibration, GAT-MSE Retraining & Hybrid GAT+XGBoost.

Refines Session 3 on the EXACT same match-grouped train/val/test splits (seed=42):
  1. Model E (GAT-MSE): Two-Head GATv2Conv retrained with masked IPW-weighted MSELoss
     + gradient clipping (max_norm=1.0), saved to models/gat_mse_commit_contain.pt.
  2. Model F (Hybrid GAT+XGB): Two-Head XGBoost (IPW) on FULL_FEATURES + GAT attention
     scalars (gat_mean_cover_attn, gat_max_cover_attn, gat_ball_attn) + 8-d PCA of
     GAT presser embeddings (PCA fitted strictly on train).
  3. Decomposed Commit Estimator:
     ev_commit_decomp(s) = P(win | s) * EV_win(s) + (1 - P(win | s)) * EV_lost(s).
  4. Validation-Calibrated Decision Boundary (tau = 80th percentile of val advantage_commit,
     plus mean-centered tau logged for comparison) to remove unobserved micro-kinematic
     selection offset.
  5. Zero-leakage 5-fold match-grouped OOF Player DDQ leaderboard (inner match-grouped
     val split per fold for early stopping & tau calibration).

Overwrites:
  - models/gat_mse_commit_contain.pt (ignored)
  - data/processed/test_predictions.parquet (ignored)
  - results/metrics.json (tracked)
  - results/player_ddq.csv (tracked)
"""

from __future__ import annotations

import json
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

OUTFIELD_ROLES = ["CB", "FB/WB", "CDM", "CM/AM", "ATT"]
DEFENDER_LEADERBOARD_ROLES = {"CB", "FB/WB", "CDM"}
PITCH_ZONES = ["central", "half_space", "wide"]

BASE_NUMERIC_COLS = [
    "ball_x",
    "ball_y",
    "presser_x",
    "presser_y",
    "dist_presser_to_ball",
    "ball_dist_to_def_goal",
    "ball_angle_to_def_goal",
    "ball_dist_to_touchline",
    "epv_before",
    "counterpress",
    "minute",
    "prev_dx",
    "prev_dy",
    "prev_speed_proxy",
    "attack_progressing",
]

COVER_CONTEXT_COLS = [
    "n_def_visible",
    "n_att_visible",
    "num_advantage",
    "n_cover_goal_side",
    "has_cover_goal_side",
    "nearest_cover_dist",
    "nearest_cover_x_diff",
    "cover_in_goal_corridor",
    "n_open_attackers",
    "nearest_att_option_dist",
    "visible_area_sqm",
]


# ---------------------------------------------------------------------------
# Feature Matrix & Metrics Helpers
# ---------------------------------------------------------------------------
def build_feature_matrices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    role_dummies = pd.DataFrame(
        {f"role_{r}": (df["defender_role"] == r).astype(np.float32) for r in OUTFIELD_ROLES},
        index=df.index,
    )
    zone_dummies = pd.DataFrame(
        {f"zone_{z}": (df["pitch_zone"] == z).astype(np.float32) for z in PITCH_ZONES},
        index=df.index,
    )
    base_df = pd.concat(
        [df[BASE_NUMERIC_COLS].astype(np.float32), role_dummies, zone_dummies],
        axis=1,
    )
    full_df = pd.concat(
        [base_df, df[COVER_CONTEXT_COLS].astype(np.float32)],
        axis=1,
    )
    return base_df, full_df, list(base_df.columns), list(full_df.columns)


def eval_two_head_predictions(
    y_true: np.ndarray,
    action: np.ndarray,
    ev_commit: np.ndarray,
    ev_hold: np.ndarray,
) -> dict[str, float]:
    y_pred = np.where(action == 1, ev_commit, ev_hold)
    mask_c = action == 1
    mask_h = action == 0
    return {
        "overall_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "overall_mae": float(mean_absolute_error(y_true, y_pred)),
        "commit_rmse": float(np.sqrt(mean_squared_error(y_true[mask_c], y_pred[mask_c]))),
        "hold_rmse": float(np.sqrt(mean_squared_error(y_true[mask_h], y_pred[mask_h]))),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0,
    }


# ---------------------------------------------------------------------------
# Propensity Model + Stabilized IPW (Identical to Session 3)
# ---------------------------------------------------------------------------
def train_propensity_model(
    X_tr: pd.DataFrame,
    a_tr: np.ndarray,
    X_va: pd.DataFrame,
    a_va: np.ndarray,
    X_te: pd.DataFrame,
    a_te: np.ndarray,
    X_all: pd.DataFrame,
    a_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    prop_clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=40,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    prop_clf.fit(
        X_tr,
        a_tr,
        eval_set=[(X_va, a_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    p_va_raw = np.clip(prop_clf.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
    logit_va = np.log(p_va_raw / (1.0 - p_va_raw)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, random_state=SEED)
    calibrator.fit(logit_va, a_va)

    def predict_calibrated(X: pd.DataFrame) -> np.ndarray:
        p_raw = np.clip(prop_clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        logits = np.log(p_raw / (1.0 - p_raw)).reshape(-1, 1)
        return calibrator.predict_proba(logits)[:, 1]

    p_te = predict_calibrated(X_te)
    p_all = predict_calibrated(X_all)

    p_bar = float(np.mean(a_tr))
    p_clipped = np.clip(p_all, 0.05, 0.95)
    w_all = np.where(a_all == 1, p_bar / p_clipped, (1.0 - p_bar) / (1.0 - p_clipped))
    w_all = np.clip(w_all, 0.2, 5.0).astype(np.float32)

    metrics = {
        "test_roc_auc": float(roc_auc_score(a_te, p_te)),
        "test_brier": float(brier_score_loss(a_te, p_te)),
        "train_commit_rate": p_bar,
        "ipw_min": float(np.min(w_all)),
        "ipw_mean": float(np.mean(w_all)),
        "ipw_max": float(np.max(w_all)),
    }
    return p_all, w_all, metrics


# ---------------------------------------------------------------------------
# Tabular Two-Head Trainers
# ---------------------------------------------------------------------------
def get_xgb_reg_params() -> dict[str, Any]:
    return dict(
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=50,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )


def train_two_head_xgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    a_va: np.ndarray,
) -> tuple[xgb.XGBRegressor, xgb.XGBRegressor]:
    params = get_xgb_reg_params()
    m_commit = xgb.XGBRegressor(**params)
    tr_c, va_c = a_tr == 1, a_va == 1
    m_commit.fit(
        X_tr.loc[tr_c],
        y_tr[tr_c],
        sample_weight=w_tr[tr_c],
        eval_set=[(X_va.loc[va_c], y_va[va_c])],
        verbose=False,
    )

    m_hold = xgb.XGBRegressor(**params)
    tr_h, va_h = a_tr == 0, a_va == 0
    m_hold.fit(
        X_tr.loc[tr_h],
        y_tr[tr_h],
        sample_weight=w_tr[tr_h],
        eval_set=[(X_va.loc[va_h], y_va[va_h])],
        verbose=False,
    )
    return m_commit, m_hold


def train_two_head_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    a_va: np.ndarray,
) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]:
    params = dict(
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    m_commit = lgb.LGBMRegressor(**params)
    tr_c, va_c = a_tr == 1, a_va == 1
    m_commit.fit(
        X_tr.loc[tr_c],
        y_tr[tr_c],
        sample_weight=w_tr[tr_c],
        eval_set=[(X_va.loc[va_c], y_va[va_c])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    m_hold = lgb.LGBMRegressor(**params)
    tr_h, va_h = a_tr == 0, a_va == 0
    m_hold.fit(
        X_tr.loc[tr_h],
        y_tr[tr_h],
        sample_weight=w_tr[tr_h],
        eval_set=[(X_va.loc[va_h], y_va[va_h])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return m_commit, m_hold


# ---------------------------------------------------------------------------
# Decomposed Commit Estimator: P(win|s)*EV_win(s) + (1-P(win|s))*EV_lost(s)
# ---------------------------------------------------------------------------
def train_decomposed_commit(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    cw_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    a_va: np.ndarray,
    cw_va: np.ndarray,
    X_te: pd.DataFrame,
    a_te: np.ndarray,
    cw_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    tr_c = a_tr == 1
    va_c = a_va == 1
    te_c = a_te == 1

    # Model D: P(commit_won | s)
    clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        eval_metric="logloss",
        early_stopping_rounds=50,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(
        X_tr.loc[tr_c],
        cw_tr[tr_c],
        eval_set=[(X_va.loc[va_c], cw_va[va_c])],
        verbose=False,
    )
    p_win_va = clf.predict_proba(X_va)[:, 1].astype(np.float32)
    p_win_te = clf.predict_proba(X_te)[:, 1].astype(np.float32)

    # EV_win(s) trained on commit_won == 1
    params = get_xgb_reg_params()
    tr_w = tr_c & (cw_tr == 1)
    va_w = va_c & (cw_va == 1)
    m_win = xgb.XGBRegressor(**params)
    m_win.fit(
        X_tr.loc[tr_w],
        y_tr[tr_w],
        sample_weight=w_tr[tr_w],
        eval_set=[(X_va.loc[va_w], y_va[va_w])],
        verbose=False,
    )

    # EV_lost(s) trained on commit_won == 0
    tr_l = tr_c & (cw_tr == 0)
    va_l = va_c & (cw_va == 0)
    m_lost = xgb.XGBRegressor(**params)
    m_lost.fit(
        X_tr.loc[tr_l],
        y_tr[tr_l],
        sample_weight=w_tr[tr_l],
        eval_set=[(X_va.loc[va_l], y_va[va_l])],
        verbose=False,
    )

    ev_win_va = m_win.predict(X_va).astype(np.float32)
    ev_lost_va = m_lost.predict(X_va).astype(np.float32)
    ev_decomp_va = p_win_va * ev_win_va + (1.0 - p_win_va) * ev_lost_va

    ev_win_te = m_win.predict(X_te).astype(np.float32)
    ev_lost_te = m_lost.predict(X_te).astype(np.float32)
    ev_decomp_te = p_win_te * ev_win_te + (1.0 - p_win_te) * ev_lost_te

    cw_metrics = {
        "test_roc_auc": float(roc_auc_score(cw_te[te_c], p_win_te[te_c])),
        "test_brier": float(brier_score_loss(cw_te[te_c], p_win_te[te_c])),
        "n_test_commits": int(te_c.sum()),
        "mean_ev_win_test": float(np.mean(ev_win_te)),
        "mean_ev_lost_test": float(np.mean(ev_lost_te)),
    }
    return ev_decomp_va, ev_decomp_te, p_win_te, ev_win_te, cw_metrics


# ---------------------------------------------------------------------------
# Model E: Two-Head PyTorch GATv2Conv Retrained with Masked IPW MSELoss
# ---------------------------------------------------------------------------
class TwoHeadCommitContainGAT(nn.Module):
    def __init__(
        self,
        in_channels: int = 8,
        edge_dim: int = 4,
        ctx_dim: int = 8,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gat1 = GATv2Conv(
            in_channels=in_channels,
            out_channels=hidden_dim,
            heads=heads,
            concat=True,
            edge_dim=edge_dim,
            dropout=dropout,
            add_self_loops=True,
        )
        self.ln1 = nn.LayerNorm(hidden_dim * heads)

        self.gat2 = GATv2Conv(
            in_channels=hidden_dim * heads,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,
            edge_dim=edge_dim,
            dropout=dropout,
            add_self_loops=True,
        )
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        pooled_dim = hidden_dim * 3 + in_channels * 2 + ctx_dim
        self.shared_mlp = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head_commit = nn.Linear(hidden_dim, 1)
        self.head_hold = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.head_commit.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head_commit.bias)
        nn.init.normal_(self.head_hold.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head_hold.bias)

    @staticmethod
    def _masked_pool(h: torch.Tensor, mask: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        masked_h = h * mask.unsqueeze(-1)
        out = torch.zeros((num_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
        cnt = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype)
        out.index_add_(0, batch, masked_h)
        cnt.index_add_(0, batch, mask.unsqueeze(-1))
        return out / cnt.clamp(min=1.0)

    def forward(
        self,
        data: Data,
        return_extras: bool = False,
    ) -> Any:
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        h = self.gat1(x, edge_index, edge_attr=edge_attr)
        h = self.drop(self.act(self.ln1(h)))

        if return_extras:
            h, attn_tuple = self.gat2(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
        else:
            h = self.gat2(h, edge_index, edge_attr=edge_attr)
            attn_tuple = None
        h = self.act(self.ln2(h))

        presser_mask = (x[:, 5] > 0.5).to(h.dtype)
        bc_mask = (x[:, 6] > 0.5).to(h.dtype)

        h_presser = self._masked_pool(h, presser_mask, batch, num_graphs)
        h_bc = self._masked_pool(h, bc_mask, batch, num_graphs)
        h_global = global_mean_pool(h, batch)

        x_presser_raw = self._masked_pool(x, presser_mask, batch, num_graphs)
        x_bc_raw = self._masked_pool(x, bc_mask, batch, num_graphs)

        ctx = data.ctx.view(num_graphs, -1)
        fused = torch.cat([h_presser, h_bc, h_global, x_presser_raw, x_bc_raw, ctx], dim=-1)
        z = self.shared_mlp(fused)

        ev_commit = self.head_commit(z).squeeze(-1)
        ev_hold = self.head_hold(z).squeeze(-1)
        if return_extras:
            return ev_commit, ev_hold, h_presser, attn_tuple
        return ev_commit, ev_hold


def extract_gat_features(
    model: TwoHeadCommitContainGAT,
    loader: DataLoader,
    target_scale: float,
) -> dict[str, np.ndarray]:
    model.eval()
    ev_c_list: list[np.ndarray] = []
    ev_h_list: list[np.ndarray] = []
    emb_list: list[np.ndarray] = []
    cover_mean_list: list[float] = []
    cover_max_list: list[float] = []
    ball_attn_list: list[float] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            ev_c, ev_h, h_presser, (att_edge_idx, att_alpha) = model(batch, return_extras=True)
            ev_c_list.append((ev_c / target_scale).cpu().numpy())
            ev_h_list.append((ev_h / target_scale).cpu().numpy())
            emb_list.append(h_presser.cpu().numpy())

            alpha_mean_heads = att_alpha.mean(dim=-1).cpu().numpy()
            src_all = att_edge_idx[0].cpu().numpy()
            dst_all = att_edge_idx[1].cpu().numpy()
            x_np = batch.x.cpu().numpy()
            b_np = batch.batch.cpu().numpy()
            edge_graph = b_np[dst_all]

            n_g = int(batch.num_graphs)
            is_presser_dst = x_np[dst_all, 5] > 0.5
            is_def_src = x_np[src_all, 4] > 0.5
            is_bc_src = x_np[src_all, 6] > 0.5
            not_self = src_all != dst_all
            is_goal_side_src = x_np[src_all, 0] > x_np[dst_all, 0]

            cover_mask = is_presser_dst & is_def_src & not_self & is_goal_side_src
            ball_mask = is_presser_dst & is_bc_src & not_self

            per_g_cover: list[list[float]] = [[] for _ in range(n_g)]
            per_g_ball: list[list[float]] = [[] for _ in range(n_g)]

            for e_i in np.nonzero(cover_mask)[0]:
                per_g_cover[int(edge_graph[e_i])].append(float(alpha_mean_heads[e_i]))
            for e_i in np.nonzero(ball_mask)[0]:
                per_g_ball[int(edge_graph[e_i])].append(float(alpha_mean_heads[e_i]))

            for vals in per_g_cover:
                if vals:
                    cover_mean_list.append(float(np.mean(vals)))
                    cover_max_list.append(float(np.max(vals)))
                else:
                    cover_mean_list.append(0.0)
                    cover_max_list.append(0.0)
            for vals in per_g_ball:
                ball_attn_list.append(float(np.mean(vals)) if vals else 0.0)

    return {
        "gat_ev_commit": np.concatenate(ev_c_list).astype(np.float32),
        "gat_ev_hold": np.concatenate(ev_h_list).astype(np.float32),
        "gat_presser_emb": np.vstack(emb_list).astype(np.float32),
        "gat_mean_cover_attn": np.asarray(cover_mean_list, dtype=np.float32),
        "gat_max_cover_attn": np.asarray(cover_max_list, dtype=np.float32),
        "gat_ball_attn": np.asarray(ball_attn_list, dtype=np.float32),
    }


def train_and_extract_gat_mse(
    graphs: list[Data],
    df: pd.DataFrame,
    w_all: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    tr_mask = (df["split"] == "train").to_numpy()
    cont_raw = df[["epv_before", "prev_dx", "prev_dy"]].to_numpy(dtype=np.float32)
    mu = cont_raw[tr_mask].mean(axis=0)
    sd = np.where(cont_raw[tr_mask].std(axis=0) > 1e-6, cont_raw[tr_mask].std(axis=0), 1.0)
    cont_norm = (cont_raw - mu) / sd

    role_oh = np.column_stack(
        [(df["defender_role"] == r).to_numpy(dtype=np.float32) for r in OUTFIELD_ROLES]
    )
    ctx_all = np.hstack([cont_norm, role_oh]).astype(np.float32)

    train_graphs: list[Data] = []
    val_graphs: list[Data] = []
    splits = df["split"].to_numpy()

    for i, g in enumerate(graphs):
        g.ctx = torch.from_numpy(ctx_all[i : i + 1])
        g.ipw = torch.tensor(float(w_all[i]), dtype=torch.float32)
        if splits[i] == "train":
            train_graphs.append(g)
        elif splits[i] == "val":
            val_graphs.append(g)

    train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=256, shuffle=False)
    all_loader = DataLoader(graphs, batch_size=256, shuffle=False)

    model = TwoHeadCommitContainGAT(
        in_channels=8,
        edge_dim=4,
        ctx_dim=ctx_all.shape[1],
        hidden_dim=64,
        heads=4,
        dropout=0.2,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    target_scale = 10.0
    mse_loss_fn = nn.MSELoss(reduction="none")

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    max_epochs = 40
    early_stop_patience = 7
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "gat_mse_commit_contain.pt"

    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            ev_c, ev_h = model(batch)
            pred = torch.where(batch.y_action == 1, ev_c, ev_h)
            loss_vec = mse_loss_fn(pred, batch.y_delta_epv * target_scale) * batch.ipw
            loss = loss_vec.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            bs = int(batch.num_graphs)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                ev_c, ev_h = model(batch)
                pred = torch.where(batch.y_action == 1, ev_c, ev_h)
                loss_vec = mse_loss_fn(pred, batch.y_delta_epv * target_scale) * batch.ipw
                bs = int(batch.num_graphs)
                va_loss_sum += float(loss_vec.mean().item()) * bs
                va_n += bs

        tr_loss = tr_loss_sum / max(tr_n, 1)
        va_loss = va_loss_sum / max(va_n, 1)
        scheduler.step(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or patience_counter == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"  [GAT-MSE Epoch {epoch:02d}/{max_epochs}] "
                f"train_mse={tr_loss:.6f} | val_mse={va_loss:.6f} | lr={lr_now:.1e}"
            )
        if patience_counter >= early_stop_patience:
            print(f"  [GAT-MSE] Early stopping at epoch {epoch} (best epoch={best_epoch}, best val_mse={best_val_loss:.6f})")
            break

    train_secs = time.time() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))

    feats_all = extract_gat_features(model, all_loader, target_scale)
    info = {
        "device": str(DEVICE),
        "loss_fn": "Masked IPW-weighted MSELoss (target_scale=10.0, clip_grad_norm=1.0)",
        "best_epoch": best_epoch,
        "best_val_mse_scaled": float(best_val_loss),
        "train_seconds": round(train_secs, 2),
        "checkpoint": ckpt_path.as_posix(),
    }
    return feats_all, info


# ---------------------------------------------------------------------------
# Zero-Leakage 5-Fold Match-Grouped OOF Calibrated Player DDQ
# ---------------------------------------------------------------------------
def compute_oof_calibrated_player_ddq(
    df: pd.DataFrame,
    X_full: pd.DataFrame,
    w_all: np.ndarray,
) -> pd.DataFrame:
    gkf = GroupKFold(n_splits=5)
    groups = df["match_id"].to_numpy()
    y = df["delta_epv"].to_numpy(dtype=np.float32)
    a = df["action"].to_numpy(dtype=np.int64)

    oof_ev_c = np.zeros(len(df), dtype=np.float32)
    oof_ev_h = np.zeros(len(df), dtype=np.float32)
    oof_tau = np.zeros(len(df), dtype=np.float32)

    for fold_i, (tr_val_idx, test_fold_idx) in enumerate(gkf.split(X_full, y, groups)):
        # Inner match-grouped split (80/20 of tr_val matches) so early stopping & tau never touch test_fold_idx
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + fold_i)
        inner_tr_rel, inner_va_rel = next(gss.split(tr_val_idx, y[tr_val_idx], groups[tr_val_idx]))
        tr_idx = tr_val_idx[inner_tr_rel]
        va_idx = tr_val_idx[inner_va_rel]

        m_c, m_h = train_two_head_xgb(
            X_full.iloc[tr_idx], y[tr_idx], a[tr_idx], w_all[tr_idx],
            X_full.iloc[va_idx], y[va_idx], a[va_idx],
        )

        # Calibrate tau = 80th percentile of advantage_commit strictly on inner_val
        va_adv = m_h.predict(X_full.iloc[va_idx]) - m_c.predict(X_full.iloc[va_idx])
        tau_fold = float(np.percentile(va_adv, 80))

        oof_ev_c[test_fold_idx] = m_c.predict(X_full.iloc[test_fold_idx]).astype(np.float32)
        oof_ev_h[test_fold_idx] = m_h.predict(X_full.iloc[test_fold_idx]).astype(np.float32)
        oof_tau[test_fold_idx] = tau_fold

    oof_df = df[["player_id", "player_name", "team_name", "defender_role", "action", "delta_epv"]].copy()
    oof_df["ev_commit"] = oof_ev_c
    oof_df["ev_hold"] = oof_ev_h
    oof_df["advantage_commit"] = oof_ev_h - oof_ev_c
    oof_df["calibrated_adv"] = oof_df["advantage_commit"] - oof_tau
    oof_df["optimal_action"] = (oof_df["calibrated_adv"] > 0.0).astype(np.int64)
    oof_df["decision_aligned"] = (oof_df["action"] == oof_df["optimal_action"]).astype(np.int64)
    oof_df["ddq_epv_saved"] = np.where(
        oof_df["action"] == 1,
        oof_df["calibrated_adv"],
        -oof_df["calibrated_adv"],
    )

    primary_roles = (
        oof_df.groupby(["player_id", "player_name", "team_name"])["defender_role"]
        .agg(lambda s: s.value_counts().index[0])
        .rename("primary_role")
        .reset_index()
    )

    agg = (
        oof_df.groupby(["player_id", "player_name", "team_name"], as_index=False)
        .agg(
            n_engagements=("action", "size"),
            commit_rate=("action", "mean"),
            optimal_commit_rate=("optimal_action", "mean"),
            alignment_rate=("decision_aligned", "mean"),
            mean_ddq_epv_saved=("ddq_epv_saved", "mean"),
            total_ddq_epv_saved=("ddq_epv_saved", "sum"),
            actual_mean_delta_epv=("delta_epv", "mean"),
        )
        .merge(primary_roles, on=["player_id", "player_name", "team_name"], how="left")
    )

    cols_order = [
        "player_id",
        "player_name",
        "team_name",
        "primary_role",
        "n_engagements",
        "commit_rate",
        "optimal_commit_rate",
        "alignment_rate",
        "mean_ddq_epv_saved",
        "total_ddq_epv_saved",
        "actual_mean_delta_epv",
    ]
    agg = agg[cols_order]
    agg = agg[agg["n_engagements"] >= 30].sort_values(
        "mean_ddq_epv_saved", ascending=False
    ).reset_index(drop=True)
    return agg


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.time()
    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

    # 1. Load & filter outfield engagements (identical to Session 3)
    df_raw = pd.read_parquet(PROCESSED_DIR / "engagements.parquet")
    graphs_raw: list[Data] = torch.load(PROCESSED_DIR / "graphs.pt", weights_only=False)
    assert len(df_raw) == len(graphs_raw)

    keep_mask = (df_raw["defender_role"] != "GK/Other").to_numpy()
    n_excluded_gk = int((~keep_mask).sum())
    df = df_raw.loc[keep_mask].reset_index(drop=True)
    graphs = [g for g, keep in zip(graphs_raw, keep_mask) if keep]

    s_tr = set(df.loc[df["split"] == "train", "match_id"].unique())
    s_va = set(df.loc[df["split"] == "val", "match_id"].unique())
    s_te = set(df.loc[df["split"] == "test", "match_id"].unique())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

    X_base, X_full, base_cols, full_cols = build_feature_matrices(df)

    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()

    y_all = df["delta_epv"].to_numpy(dtype=np.float32)
    a_all = df["action"].to_numpy(dtype=np.int64)
    cw_all = df["commit_won"].to_numpy(dtype=np.int64)

    print("=" * 82)
    print("SESSION 3.5: DATA, PROPENSITY & IPW (IDENTICAL SPLITS TO SESSION 3)")
    print("=" * 82)
    print(f"Outfield engagements: {len(df):,} (train={tr_mask.sum():,}, val={va_mask.sum():,}, test={te_mask.sum():,})")

    p_all, w_all, prop_metrics = train_propensity_model(
        X_full.loc[tr_mask], a_all[tr_mask],
        X_full.loc[va_mask], a_all[va_mask],
        X_full.loc[te_mask], a_all[te_mask],
        X_full, a_all,
    )
    print(f"Propensity -> Test ROC-AUC: {prop_metrics['test_roc_auc']:.4f} | Brier: {prop_metrics['test_brier']:.5f}")

    # Trivial Baseline
    mean_c = float(y_all[tr_mask & (a_all == 1)].mean())
    mean_h = float(y_all[tr_mask & (a_all == 0)].mean())
    metrics_trivial = eval_two_head_predictions(
        y_all[te_mask],
        a_all[te_mask],
        np.full(te_mask.sum(), mean_c, dtype=np.float32),
        np.full(te_mask.sum(), mean_h, dtype=np.float32),
    )

    # Model A: Two-Head XGBoost (Full)
    xgb_c, xgb_h = train_two_head_xgb(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask],
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    xgb_c.save_model(MODELS_DIR / "xgb_full_commit.json")
    xgb_h.save_model(MODELS_DIR / "xgb_full_hold.json")
    xgb_va_c = xgb_c.predict(X_full.loc[va_mask]).astype(np.float32)
    xgb_va_h = xgb_h.predict(X_full.loc[va_mask]).astype(np.float32)
    xgb_te_c = xgb_c.predict(X_full.loc[te_mask]).astype(np.float32)
    xgb_te_h = xgb_h.predict(X_full.loc[te_mask]).astype(np.float32)
    metrics_xgb = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], xgb_te_c, xgb_te_h)

    # Model B: Two-Head LightGBM (Full)
    lgb_c, lgb_h = train_two_head_lgbm(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask],
    )
    with open(MODELS_DIR / "lgbm_full_commit.pkl", "wb") as f:
        pickle.dump(lgb_c, f)
    with open(MODELS_DIR / "lgbm_full_hold.pkl", "wb") as f:
        pickle.dump(lgb_h, f)
    lgb_te_c = lgb_c.predict(X_full.loc[te_mask]).astype(np.float32)
    lgb_te_h = lgb_h.predict(X_full.loc[te_mask]).astype(np.float32)
    metrics_lgb = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], lgb_te_c, lgb_te_h)

    # Model C: No-Cover Ablation (XGB Base)
    noc_c, noc_h = train_two_head_xgb(
        X_base.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_base.loc[va_mask], y_all[va_mask], a_all[va_mask],
    )
    noc_te_c = noc_c.predict(X_base.loc[te_mask]).astype(np.float32)
    noc_te_h = noc_h.predict(X_base.loc[te_mask]).astype(np.float32)
    metrics_nocover = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], noc_te_c, noc_te_h)

    # Decomposed Commit Estimator (Model D + EV_win + EV_lost)
    decomp_va_c, decomp_te_c, p_cw_te, _, metrics_cw = train_decomposed_commit(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], cw_all[tr_mask], w_all[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask], cw_all[va_mask],
        X_full.loc[te_mask], a_all[te_mask], cw_all[te_mask],
    )
    metrics_decomp = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], decomp_te_c, xgb_te_h)

    # Model E: Retrain GATv2Conv with Masked IPW MSELoss on CUDA
    print("\n" + "=" * 82)
    print("STEP 1: RETRAINING MODEL E (GATv2Conv with Masked IPW MSELoss on CUDA)")
    print("=" * 82)
    gat_feats_all, gat_info = train_and_extract_gat_mse(graphs, df, w_all)
    gat_te_c = gat_feats_all["gat_ev_commit"][te_mask]
    gat_te_h = gat_feats_all["gat_ev_hold"][te_mask]
    metrics_gat_mse = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], gat_te_c, gat_te_h)
    print(f"  Model E (GAT-MSE) -> Test RMSE: {metrics_gat_mse['overall_rmse']:.5f} | MAE: {metrics_gat_mse['overall_mae']:.5f} | R2: {metrics_gat_mse['r2']:.4f} | r: {metrics_gat_mse['pearson_r']:.4f}")

    # Model F: Hybrid GAT + XGBoost (FULL_FEATURES + GAT attention scalars + 8-d PCA of presser emb)
    print("\n" + "=" * 82)
    print("STEP 2: TRAINING MODEL F (HYBRID GAT + XGBOOST)")
    print("=" * 82)
    pca = PCA(n_components=8, random_state=SEED)
    pca.fit(gat_feats_all["gat_presser_emb"][tr_mask])
    emb_pca_all = pca.transform(gat_feats_all["gat_presser_emb"]).astype(np.float32)
    pca_var = float(np.sum(pca.explained_variance_ratio_))
    print(f"  Fitted 8-d PCA on train GAT presser embeddings (explained variance = {pca_var*100:.2f}%)")

    gat_extra_df = pd.DataFrame(
        {
            "gat_mean_cover_attn": gat_feats_all["gat_mean_cover_attn"],
            "gat_max_cover_attn": gat_feats_all["gat_max_cover_attn"],
            "gat_ball_attn": gat_feats_all["gat_ball_attn"],
            **{f"gat_emb_pca_{k}": emb_pca_all[:, k] for k in range(8)},
        },
        index=df.index,
    )
    X_hybrid = pd.concat([X_full, gat_extra_df], axis=1)

    hyb_c, hyb_h = train_two_head_xgb(
        X_hybrid.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_hybrid.loc[va_mask], y_all[va_mask], a_all[va_mask],
    )
    hyb_c.save_model(MODELS_DIR / "xgb_hybrid_commit.json")
    hyb_h.save_model(MODELS_DIR / "xgb_hybrid_hold.json")
    hyb_va_c = hyb_c.predict(X_hybrid.loc[va_mask]).astype(np.float32)
    hyb_va_h = hyb_h.predict(X_hybrid.loc[va_mask]).astype(np.float32)
    hyb_te_c = hyb_c.predict(X_hybrid.loc[te_mask]).astype(np.float32)
    hyb_te_h = hyb_h.predict(X_hybrid.loc[te_mask]).astype(np.float32)
    metrics_hybrid = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], hyb_te_c, hyb_te_h)
    print(f"  Model F (Hybrid GAT+XGB) -> Test RMSE: {metrics_hybrid['overall_rmse']:.5f} | R2: {metrics_hybrid['r2']:.4f} | r: {metrics_hybrid['pearson_r']:.4f}")

    # Select best overall model for calibrated decision boundary
    candidates = {
        "xgb_full": (metrics_xgb["overall_rmse"], xgb_va_c, xgb_va_h, xgb_te_c, xgb_te_h),
        "hybrid_gat_xgb": (metrics_hybrid["overall_rmse"], hyb_va_c, hyb_va_h, hyb_te_c, hyb_te_h),
        "decomp_commit_xgb": (metrics_decomp["overall_rmse"], decomp_va_c, xgb_va_h, decomp_te_c, xgb_te_h),
    }
    best_model_name = min(candidates.keys(), key=lambda k: candidates[k][0])
    _, best_va_c, best_va_h, best_te_c, best_te_h = candidates[best_model_name]

    # Step 3: Validation-Calibrated Decision Boundary
    val_adv_primary = best_va_h - best_va_c
    tau_p80 = float(np.percentile(val_adv_primary, 80))
    tau_mean = float(np.mean(val_adv_primary))

    val_adv_decomp = xgb_va_h - decomp_va_c
    tau_decomp_p80 = float(np.percentile(val_adv_decomp, 80))
    tau_decomp_mean = float(np.mean(val_adv_decomp))

    te_adv_primary = best_te_h - best_te_c
    te_cal_adv = te_adv_primary - tau_p80
    te_opt_action = (te_cal_adv > 0.0).astype(np.int64)
    te_aligned = (a_all[te_mask] == te_opt_action).astype(np.int64)
    te_ddq_saved = np.where(a_all[te_mask] == 1, te_cal_adv, -te_cal_adv).astype(np.float32)

    te_cal_adv_mean = te_adv_primary - tau_mean
    te_opt_action_mean = (te_cal_adv_mean > 0.0).astype(np.int64)

    # Save updated test_predictions.parquet
    test_df = df.loc[te_mask].copy().reset_index(drop=True)
    test_df["propensity_p_commit"] = p_all[te_mask].astype(np.float32)
    test_df["ipw_weight"] = w_all[te_mask].astype(np.float32)
    test_df["pred_p_commit_won"] = p_cw_te
    test_df["xgb_ev_commit"] = xgb_te_c
    test_df["xgb_ev_hold"] = xgb_te_h
    test_df["lgbm_ev_commit"] = lgb_te_c
    test_df["lgbm_ev_hold"] = lgb_te_h
    test_df["nocover_ev_commit"] = noc_te_c
    test_df["nocover_ev_hold"] = noc_te_h
    test_df["decomp_ev_commit"] = decomp_te_c
    test_df["gat_ev_commit"] = gat_te_c
    test_df["gat_ev_hold"] = gat_te_h
    test_df["hybrid_ev_commit"] = hyb_te_c
    test_df["hybrid_ev_hold"] = hyb_te_h
    test_df["gat_mean_cover_attn"] = gat_feats_all["gat_mean_cover_attn"][te_mask]
    test_df["gat_max_cover_attn"] = gat_feats_all["gat_max_cover_attn"][te_mask]
    test_df["gat_ball_attn"] = gat_feats_all["gat_ball_attn"][te_mask]

    test_df["ev_commit"] = best_te_c
    test_df["ev_hold"] = best_te_h
    test_df["advantage_commit"] = te_adv_primary
    test_df["tau_val_p80"] = tau_p80
    test_df["calibrated_adv"] = te_cal_adv
    test_df["optimal_action"] = te_opt_action
    test_df["decision_aligned"] = te_aligned
    test_df["ddq_epv_saved"] = te_ddq_saved

    test_pred_path = PROCESSED_DIR / "test_predictions.parquet"
    test_df.to_parquet(test_pred_path, index=False)

    # Step 4: Recompute zero-leakage 5-fold match-grouped OOF Calibrated Player DDQ
    print("\nComputing zero-leakage 5-fold match-grouped OOF Calibrated Player DDQ...")
    player_ddq = compute_oof_calibrated_player_ddq(df, X_full, w_all)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ddq_path = RESULTS_DIR / "player_ddq.csv"
    player_ddq.to_csv(ddq_path, index=False)

    # -----------------------------------------------------------------------
    # Print Full Comparison Table, Calibration, Tactical Checks & Leaderboard
    # -----------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("UPDATED TEST-SET MODEL COMPARISON TABLE (Session 3.5)")
    print("=" * 84)
    rows_table = [
        ("Trivial Mean Baseline", metrics_trivial),
        ("Model C: XGB No-Cover (Base)", metrics_nocover),
        ("Model A: XGB Full (IPW)", metrics_xgb),
        ("Model B: LGBM Full (IPW)", metrics_lgb),
        ("Model E: GAT-MSE 360 (CUDA)", metrics_gat_mse),
        ("Model F: Hybrid GAT+XGB (IPW)", metrics_hybrid),
        ("Decomposed Commit + XGB Hold", metrics_decomp),
    ]
    print(f"  {'Model':<32} {'RMSE':>9} {'MAE':>9} {'CommitRMSE':>11} {'HoldRMSE':>10} {'R2':>8} {'Pearson r':>10}")
    print(f"  {'-'*32} {'-'*9} {'-'*9} {'-'*11} {'-'*10} {'-'*8} {'-'*10}")
    for name, m in rows_table:
        print(
            f"  {name:<32} {m['overall_rmse']:>9.5f} {m['overall_mae']:>9.5f} "
            f"{m['commit_rmse']:>11.5f} {m['hold_rmse']:>10.5f} {m['r2']:>8.4f} {m['pearson_r']:>10.4f}"
        )

    print(f"\n  Best primary model selected       : {best_model_name}")
    print(f"  Commit-Success Model D (test)     : ROC-AUC={metrics_cw['test_roc_auc']:.4f} | Brier={metrics_cw['test_brier']:.5f}")
    print(f"  Primary val tau (P80 / Mean)      : tau_p80={tau_p80:.5f} | tau_mean={tau_mean:.5f}")
    print(f"  Decomposed val tau (P80 / Mean)   : tau_p80={tau_decomp_p80:.5f} | tau_mean={tau_decomp_mean:.5f}")
    print(f"  Test OptCommit% (P80 vs Mean tau) : {te_opt_action.mean()*100:.2f}% vs {te_opt_action_mean.mean()*100:.2f}% (Empirical Commit% = {a_all[te_mask].mean()*100:.2f}%)")

    print("\n" + "=" * 84)
    print(f"UPDATED TACTICAL SANITY CHECKS (Test Split, Primary={best_model_name}, tau=val_P80)")
    print("=" * 84)
    tactical_summary: dict[str, Any] = {}

    print("\n  By defender_role:")
    print(f"  {'Role':<10} {'N':>6} {'ActualCommit%':>14} {'CalOptCommit%':>14} {'Aligned%':>10} {'MeanCalAdv':>12}")
    tactical_summary["by_role"] = {}
    for role in OUTFIELD_ROLES:
        sub = test_df[test_df["defender_role"] == role]
        rec = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "calibrated_opt_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_calibrated_adv": float(sub["calibrated_adv"].mean()),
        }
        tactical_summary["by_role"][role] = rec
        print(
            f"  {role:<10} {rec['n']:>6,} {rec['actual_commit_rate']*100:>13.2f}% "
            f"{rec['calibrated_opt_commit_rate']*100:>13.2f}% {rec['alignment_rate']*100:>9.2f}% "
            f"{rec['mean_calibrated_adv']:>12.5f}"
        )

    print("\n  By n_cover_goal_side (0 vs 1 vs 2+):")
    print(f"  {'CoverBin':<10} {'N':>6} {'ActualCommit%':>14} {'CalOptCommit%':>14} {'Aligned%':>10} {'MeanCalAdv':>12}")
    tactical_summary["by_cover"] = {}
    for lbl, mask in [
        ("0", test_df["n_cover_goal_side"] == 0),
        ("1", test_df["n_cover_goal_side"] == 1),
        ("2+", test_df["n_cover_goal_side"] >= 2),
    ]:
        sub = test_df[mask]
        rec = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "calibrated_opt_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_calibrated_adv": float(sub["calibrated_adv"].mean()),
        }
        tactical_summary["by_cover"][lbl] = rec
        print(
            f"  {lbl:<10} {rec['n']:>6,} {rec['actual_commit_rate']*100:>13.2f}% "
            f"{rec['calibrated_opt_commit_rate']*100:>13.2f}% {rec['alignment_rate']*100:>9.2f}% "
            f"{rec['mean_calibrated_adv']:>12.5f}"
        )

    print("\n  By pitch_zone:")
    print(f"  {'Zone':<12} {'N':>6} {'ActualCommit%':>14} {'CalOptCommit%':>14} {'Aligned%':>10} {'MeanCalAdv':>12}")
    tactical_summary["by_zone"] = {}
    for zone in PITCH_ZONES:
        sub = test_df[test_df["pitch_zone"] == zone]
        rec = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "calibrated_opt_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_calibrated_adv": float(sub["calibrated_adv"].mean()),
        }
        tactical_summary["by_zone"][zone] = rec
        print(
            f"  {zone:<12} {rec['n']:>6,} {rec['actual_commit_rate']*100:>13.2f}% "
            f"{rec['calibrated_opt_commit_rate']*100:>13.2f}% {rec['alignment_rate']*100:>9.2f}% "
            f"{rec['mean_calibrated_adv']:>12.5f}"
        )

    def_ddq = player_ddq[player_ddq["primary_role"].isin(DEFENDER_LEADERBOARD_ROLES)].reset_index(drop=True)
    print("\n" + "=" * 84)
    print(f"UPDATED CALIBRATED PLAYER DDQ LEADERBOARD (CB / FB/WB / CDM, n >= 30 | {len(def_ddq)} defenders)")
    print("=" * 84)
    disp_cols = [
        "player_name",
        "team_name",
        "primary_role",
        "n_engagements",
        "commit_rate",
        "optimal_commit_rate",
        "alignment_rate",
        "mean_ddq_epv_saved",
        "total_ddq_epv_saved",
    ]
    print("\n  --- Top 10 Defenders by Calibrated Mean DDQ EPV Saved ---")
    print(def_ddq[disp_cols].head(10).to_string(index=False))

    print("\n  --- Bottom 10 Defenders by Calibrated Mean DDQ EPV Saved ---")
    print(def_ddq[disp_cols].tail(10).to_string(index=False))

    elapsed = time.time() - t_start
    metrics_payload = {
        "session": "3.5",
        "seed": SEED,
        "device": str(DEVICE),
        "n_outfield_engagements": int(len(df)),
        "n_excluded_gk_other": n_excluded_gk,
        "split_counts": {
            "train": int(tr_mask.sum()),
            "val": int(va_mask.sum()),
            "test": int(te_mask.sum()),
        },
        "propensity": prop_metrics,
        "commit_success": metrics_cw,
        "models_test": {
            "trivial_mean": metrics_trivial,
            "model_c_xgb_nocover": metrics_nocover,
            "model_a_xgb_full": metrics_xgb,
            "model_b_lgbm_full": metrics_lgb,
            "model_e_gat_mse_360": metrics_gat_mse,
            "model_f_hybrid_gat_xgb": metrics_hybrid,
            "decomposed_commit_xgb_hold": metrics_decomp,
        },
        "ablation_deltas": {
            "xgb_full_vs_nocover_rmse_gain": float(metrics_nocover["overall_rmse"] - metrics_xgb["overall_rmse"]),
            "hybrid_vs_xgb_full_rmse_gain": float(metrics_xgb["overall_rmse"] - metrics_hybrid["overall_rmse"]),
            "gat_mse_vs_trivial_rmse_gain": float(metrics_trivial["overall_rmse"] - metrics_gat_mse["overall_rmse"]),
        },
        "gat_mse_training": {**gat_info, "pca_8d_explained_variance": pca_var},
        "calibration": {
            "best_primary_model": best_model_name,
            "tau_val_p80": tau_p80,
            "tau_val_mean": tau_mean,
            "tau_decomp_val_p80": tau_decomp_p80,
            "tau_decomp_val_mean": tau_decomp_mean,
            "test_empirical_commit_rate": float(a_all[te_mask].mean()),
            "test_calibrated_opt_commit_rate_p80": float(te_opt_action.mean()),
            "test_calibrated_opt_commit_rate_mean": float(te_opt_action_mean.mean()),
            "test_alignment_rate_p80": float(te_aligned.mean()),
        },
        "tactical_sanity_test": tactical_summary,
        "leaderboard_counts": {
            "total_outfield_players_ge30": int(len(player_ddq)),
            "defenders_cb_fb_cdm_ge30": int(len(def_ddq)),
        },
        "runtime_seconds": round(elapsed, 2),
    }
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved: {test_pred_path} ({test_pred_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Saved: {ddq_path} ({len(player_ddq)} players)")
    print(f"Saved: {RESULTS_DIR / 'metrics.json'}")
    print(f"Total runtime: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
