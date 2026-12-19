"""Session 3: Counterfactual Modeling Suite for Commit-or-Contain Defensive Decisions.

Trains and evaluates on identical match-grouped train/val/test splits (seed=42):
  - Propensity model P(Commit | s) + stabilized IPW weights
  - Model A: Two-Head XGBoost (Full Features, IPW-weighted)
  - Model B: Two-Head LightGBM (Full Features, IPW-weighted)
  - Model C: No-Cover Ablation (Two-Head XGBoost on BASE_FEATURES only, IPW-weighted)
  - Model D: Commit-Success Auxiliary Classifier P(commit_won | s)
  - Model E: Two-Head PyTorch Geometric GATv2Conv on 360 freeze-frame graphs (CUDA)

Exports:
  - models/gat_commit_contain.pt (ignored by Git)
  - models/xgb_full_commit.json, models/xgb_full_hold.json (ignored by Git)
  - models/lgbm_full_commit.pkl, models/lgbm_full_hold.pkl (ignored by Git)
  - data/processed/test_predictions.parquet (ignored by Git)
  - results/player_ddq.csv (tracked by Git, 5-fold match-grouped OOF across all outfield matches)
  - results/metrics.json (tracked by Git)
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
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
# Feature Matrix Builder (strictly no post-event or target leakage)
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


# ---------------------------------------------------------------------------
# Evaluation Helper
# ---------------------------------------------------------------------------
def eval_two_head_predictions(
    y_true: np.ndarray,
    action: np.ndarray,
    ev_commit: np.ndarray,
    ev_hold: np.ndarray,
) -> dict[str, float]:
    y_pred = np.where(action == 1, ev_commit, ev_hold)
    mask_c = action == 1
    mask_h = action == 0

    overall_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    overall_mae = float(mean_absolute_error(y_true, y_pred))
    commit_rmse = float(np.sqrt(mean_squared_error(y_true[mask_c], y_pred[mask_c])))
    hold_rmse = float(np.sqrt(mean_squared_error(y_true[mask_h], y_pred[mask_h])))
    r2 = float(r2_score(y_true, y_pred))
    r_val = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0

    return {
        "overall_rmse": overall_rmse,
        "overall_mae": overall_mae,
        "commit_rmse": commit_rmse,
        "hold_rmse": hold_rmse,
        "r2": r2,
        "pearson_r": r_val,
    }


# ---------------------------------------------------------------------------
# Propensity Model + Stabilized IPW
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

    # Platt calibration on validation set (zero test leakage)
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
# Tabular Two-Head Trainers (XGBoost & LightGBM)
# ---------------------------------------------------------------------------
def train_two_head_xgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    a_va: np.ndarray,
    X_eval: pd.DataFrame,
) -> tuple[xgb.XGBRegressor, xgb.XGBRegressor, np.ndarray, np.ndarray]:
    params = dict(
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

    ev_c = m_commit.predict(X_eval).astype(np.float32)
    ev_h = m_hold.predict(X_eval).astype(np.float32)
    return m_commit, m_hold, ev_c, ev_h


def train_two_head_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    a_va: np.ndarray,
    X_eval: pd.DataFrame,
) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor, np.ndarray, np.ndarray]:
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

    ev_c = m_commit.predict(X_eval).astype(np.float32)
    ev_h = m_hold.predict(X_eval).astype(np.float32)
    return m_commit, m_hold, ev_c, ev_h


# ---------------------------------------------------------------------------
# Model D: Commit-Success Auxiliary Classifier P(commit_won | s)
# ---------------------------------------------------------------------------
def train_commit_success_model(
    X_tr: pd.DataFrame,
    a_tr: np.ndarray,
    cw_tr: np.ndarray,
    X_va: pd.DataFrame,
    a_va: np.ndarray,
    cw_va: np.ndarray,
    X_te: pd.DataFrame,
    a_te: np.ndarray,
    cw_te: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    tr_c = a_tr == 1
    va_c = a_va == 1
    te_c = a_te == 1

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
    p_te_all = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    metrics = {
        "test_roc_auc": float(roc_auc_score(cw_te[te_c], p_te_all[te_c])),
        "test_brier": float(brier_score_loss(cw_te[te_c], p_te_all[te_c])),
        "n_test_commits": int(te_c.sum()),
    }
    return p_te_all, metrics


# ---------------------------------------------------------------------------
# Model E: Two-Head PyTorch Geometric GATv2Conv (CUDA)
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
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        h = self.gat1(x, edge_index, edge_attr=edge_attr)
        h = self.drop(self.act(self.ln1(h)))

        if return_attention:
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
        if return_attention:
            assert attn_tuple is not None
            return ev_commit, ev_hold, attn_tuple
        return ev_commit, ev_hold


def train_and_eval_gat(
    graphs: list[Data],
    df: pd.DataFrame,
    w_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    # Build normalized graph-level context [epv_before, prev_dx, prev_dy, role_onehot(5)]
    tr_mask = (df["split"] == "train").to_numpy()
    cont_raw = df[["epv_before", "prev_dx", "prev_dy"]].to_numpy(dtype=np.float32)
    mu = cont_raw[tr_mask].mean(axis=0)
    sd = np.where(cont_raw[tr_mask].std(axis=0) > 1e-6, cont_raw[tr_mask].std(axis=0), 1.0)
    cont_norm = (cont_raw - mu) / sd

    role_oh = np.column_stack(
        [(df["defender_role"] == r).to_numpy(dtype=np.float32) for r in OUTFIELD_ROLES]
    )
    ctx_all = np.hstack([cont_norm, role_oh]).astype(np.float32)  # [N, 8]

    train_graphs: list[Data] = []
    val_graphs: list[Data] = []
    test_graphs: list[Data] = []

    splits = df["split"].to_numpy()
    for i, g in enumerate(graphs):
        g.ctx = torch.from_numpy(ctx_all[i : i + 1])
        g.ipw = torch.tensor(float(w_all[i]), dtype=torch.float32)
        sp = splits[i]
        if sp == "train":
            train_graphs.append(g)
        elif sp == "val":
            val_graphs.append(g)
        else:
            test_graphs.append(g)

    train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=256, shuffle=False)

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
    # Target scale 10x improves gradient conditioning for ~0.01-scale delta_epv;
    # HuberLoss(delta=0.5) on 10x-scaled targets is mathematically equivalent to delta=0.05 on raw delta_epv.
    target_scale = 10.0
    huber = nn.HuberLoss(delta=0.05 * target_scale, reduction="none")

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    max_epochs = 40
    early_stop_patience = 7
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "gat_commit_contain.pt"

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
            loss_vec = huber(pred, batch.y_delta_epv * target_scale) * batch.ipw
            loss = loss_vec.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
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
                loss_vec = huber(pred, batch.y_delta_epv * target_scale) * batch.ipw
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
                f"  [GAT Epoch {epoch:02d}/{max_epochs}] "
                f"train_loss={tr_loss:.6f} | val_loss={va_loss:.6f} | lr={lr_now:.1e}"
            )
        if patience_counter >= early_stop_patience:
            print(f"  [GAT] Early stopping at epoch {epoch} (best epoch={best_epoch}, best val_loss={best_val_loss:.6f})")
            break

    train_secs = time.time() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()

    # Predict on test set + extract presser-to-cover attention weights
    ev_c_list: list[np.ndarray] = []
    ev_h_list: list[np.ndarray] = []
    attn_mean_list: list[float] = []
    attn_max_list: list[float] = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            ev_c, ev_h, (att_edge_idx, att_alpha) = model(batch, return_attention=True)
            ev_c_list.append(ev_c.cpu().numpy())
            ev_h_list.append(ev_h.cpu().numpy())

            # Average attention over heads: shape [E]
            alpha_mean_heads = att_alpha.mean(dim=-1).cpu().numpy()
            src_all = att_edge_idx[0].cpu().numpy()
            dst_all = att_edge_idx[1].cpu().numpy()
            x_np = batch.x.cpu().numpy()
            b_np = batch.batch.cpu().numpy()
            edge_graph = b_np[dst_all]

            # For each graph in batch, extract attention on edges from goal-side cover teammates -> presser
            # (In GATv2Conv, message passes src -> dst, so edges into dst=presser show how much presser attends to cover!)
            n_g = int(batch.num_graphs)
            is_presser_dst = x_np[dst_all, 5] > 0.5
            is_def_src = x_np[src_all, 4] > 0.5
            not_self = src_all != dst_all
            is_goal_side_src = x_np[src_all, 0] > x_np[dst_all, 0]
            cover_edge_mask = is_presser_dst & is_def_src & not_self & is_goal_side_src

            per_graph_vals: list[list[float]] = [[] for _ in range(n_g)]
            for e_i in np.nonzero(cover_edge_mask)[0]:
                per_graph_vals[int(edge_graph[e_i])].append(float(alpha_mean_heads[e_i]))

            for vals in per_graph_vals:
                if vals:
                    attn_mean_list.append(float(np.mean(vals)))
                    attn_max_list.append(float(np.max(vals)))
                else:
                    attn_mean_list.append(0.0)
                    attn_max_list.append(0.0)

    gat_ev_c = (np.concatenate(ev_c_list) / target_scale).astype(np.float32)
    gat_ev_h = (np.concatenate(ev_h_list) / target_scale).astype(np.float32)
    attn_mean = np.asarray(attn_mean_list, dtype=np.float32)
    attn_max = np.asarray(attn_max_list, dtype=np.float32)

    info = {
        "device": str(DEVICE),
        "best_epoch": best_epoch,
        "best_val_huber_loss": float(best_val_loss),
        "train_seconds": round(train_secs, 2),
        "test_presser_to_cover_attn_mean": float(np.mean(attn_mean[attn_mean > 0])) if np.any(attn_mean > 0) else 0.0,
        "test_presser_to_cover_attn_max_avg": float(np.mean(attn_max[attn_max > 0])) if np.any(attn_max > 0) else 0.0,
    }
    return gat_ev_c, gat_ev_h, attn_mean, attn_max, info


# ---------------------------------------------------------------------------
# 5-Fold Match-Grouped OOF Scouting Predictions for Player DDQ Leaderboard
# ---------------------------------------------------------------------------
def compute_oof_player_ddq(
    df: pd.DataFrame,
    X_full: pd.DataFrame,
    w_all: np.ndarray,
    best_tabular_family: str,
) -> pd.DataFrame:
    gkf = GroupKFold(n_splits=5)
    groups = df["match_id"].to_numpy()
    y = df["delta_epv"].to_numpy(dtype=np.float32)
    a = df["action"].to_numpy(dtype=np.int64)

    oof_ev_c = np.zeros(len(df), dtype=np.float32)
    oof_ev_h = np.zeros(len(df), dtype=np.float32)

    for tr_idx, va_idx in gkf.split(X_full, y, groups):
        X_tr, X_va = X_full.iloc[tr_idx], X_full.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        a_tr, a_va = a[tr_idx], a[va_idx]
        w_tr = w_all[tr_idx]

        if best_tabular_family == "lgbm":
            _, _, ev_c, ev_h = train_two_head_lgbm(X_tr, y_tr, a_tr, w_tr, X_va, y_va, a_va, X_va)
        else:
            _, _, ev_c, ev_h = train_two_head_xgb(X_tr, y_tr, a_tr, w_tr, X_va, y_va, a_va, X_va)

        oof_ev_c[va_idx] = ev_c
        oof_ev_h[va_idx] = ev_h

    oof_df = df[["player_id", "player_name", "team_name", "defender_role", "action", "delta_epv"]].copy()
    oof_df["ev_commit"] = oof_ev_c
    oof_df["ev_hold"] = oof_ev_h
    oof_df["optimal_action"] = (oof_ev_c < oof_ev_h).astype(np.int64)
    oof_df["decision_aligned"] = (oof_df["action"] == oof_df["optimal_action"]).astype(np.int64)
    oof_df["epv_saved_vs_alt"] = np.where(
        oof_df["action"] == 1,
        oof_ev_h - oof_ev_c,
        oof_ev_c - oof_ev_h,
    )

    # Primary role per (player_id, player_name, team_name)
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
            mean_ddq_epv_saved=("epv_saved_vs_alt", "mean"),
            total_ddq_epv_saved=("epv_saved_vs_alt", "sum"),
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

    # 1. Load & filter outfield engagements
    df_raw = pd.read_parquet(PROCESSED_DIR / "engagements.parquet")
    graphs_raw: list[Data] = torch.load(PROCESSED_DIR / "graphs.pt", weights_only=False)
    assert len(df_raw) == len(graphs_raw), "Mismatch between engagements.parquet and graphs.pt"

    keep_mask = (df_raw["defender_role"] != "GK/Other").to_numpy()
    n_excluded_gk = int((~keep_mask).sum())
    df = df_raw.loc[keep_mask].reset_index(drop=True)
    graphs = [g for g, keep in zip(graphs_raw, keep_mask) if keep]
    assert len(df) == len(graphs)

    # Anti-leakage verification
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

    print("=" * 80)
    print("STEP 1: DATA & FEATURE SETS")
    print("=" * 80)
    print(f"Loaded {len(df_raw):,} engagements | Excluded GK/Other: {n_excluded_gk} | Outfield retained: {len(df):,}")
    print(f"Splits -> train: {tr_mask.sum():,} ({len(s_tr)} matches) | val: {va_mask.sum():,} ({len(s_va)} matches) | test: {te_mask.sum():,} ({len(s_te)} matches)")
    print(f"BASE_FEATURES ({len(base_cols)} cols) | FULL_FEATURES ({len(full_cols)} cols, +{len(full_cols)-len(base_cols)} cover/360 cols)")

    # 2. Propensity Model + IPW
    print("\n" + "=" * 80)
    print("STEP 2: PROPENSITY MODEL P(Commit | s) & STABILIZED IPW")
    print("=" * 80)
    p_all, w_all, prop_metrics = train_propensity_model(
        X_full.loc[tr_mask], a_all[tr_mask],
        X_full.loc[va_mask], a_all[va_mask],
        X_full.loc[te_mask], a_all[te_mask],
        X_full, a_all,
    )
    print(f"  Propensity Test ROC-AUC : {prop_metrics['test_roc_auc']:.4f}")
    print(f"  Propensity Test Brier   : {prop_metrics['test_brier']:.5f}")
    print(f"  IPW weights (min/mean/max): {prop_metrics['ipw_min']:.3f} / {prop_metrics['ipw_mean']:.3f} / {prop_metrics['ipw_max']:.3f}")

    # 3. Trivial Baseline (train action-conditional means)
    mean_c = float(y_all[tr_mask & (a_all == 1)].mean())
    mean_h = float(y_all[tr_mask & (a_all == 0)].mean())
    base_ev_c = np.full(te_mask.sum(), mean_c, dtype=np.float32)
    base_ev_h = np.full(te_mask.sum(), mean_h, dtype=np.float32)
    metrics_trivial = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], base_ev_c, base_ev_h)

    # Model A: Two-Head XGBoost (Full Features, IPW)
    print("\n" + "=" * 80)
    print("STEP 3: TRAINING MODELS A, B, C, D & E (GAT on CUDA)")
    print("=" * 80)
    xgb_c, xgb_h, xgb_ev_c, xgb_ev_h = train_two_head_xgb(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask],
        X_full.loc[te_mask],
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    xgb_c.save_model(MODELS_DIR / "xgb_full_commit.json")
    xgb_h.save_model(MODELS_DIR / "xgb_full_hold.json")
    metrics_xgb = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], xgb_ev_c, xgb_ev_h)
    print(f"  Model A (XGBoost Full)      -> Test RMSE: {metrics_xgb['overall_rmse']:.5f} | R2: {metrics_xgb['r2']:.4f}")

    # Model B: Two-Head LightGBM (Full Features, IPW)
    lgb_c, lgb_h, lgb_ev_c, lgb_ev_h = train_two_head_lgbm(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask],
        X_full.loc[te_mask],
    )
    with open(MODELS_DIR / "lgbm_full_commit.pkl", "wb") as f:
        pickle.dump(lgb_c, f)
    with open(MODELS_DIR / "lgbm_full_hold.pkl", "wb") as f:
        pickle.dump(lgb_h, f)
    metrics_lgb = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], lgb_ev_c, lgb_ev_h)
    print(f"  Model B (LightGBM Full)     -> Test RMSE: {metrics_lgb['overall_rmse']:.5f} | R2: {metrics_lgb['r2']:.4f}")

    # Model C: No-Cover Ablation (Two-Head XGBoost on BASE_FEATURES only)
    _, _, nocover_ev_c, nocover_ev_h = train_two_head_xgb(
        X_base.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask],
        X_base.loc[va_mask], y_all[va_mask], a_all[va_mask],
        X_base.loc[te_mask],
    )
    metrics_nocover = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], nocover_ev_c, nocover_ev_h)
    print(f"  Model C (XGBoost No-Cover)  -> Test RMSE: {metrics_nocover['overall_rmse']:.5f} | R2: {metrics_nocover['r2']:.4f}")

    # Model D: Commit-Success Auxiliary Classifier
    p_cw_te, metrics_cw = train_commit_success_model(
        X_full.loc[tr_mask], a_all[tr_mask], cw_all[tr_mask],
        X_full.loc[va_mask], a_all[va_mask], cw_all[va_mask],
        X_full.loc[te_mask], a_all[te_mask], cw_all[te_mask],
    )
    print(f"  Model D (Commit-Success)    -> Test ROC-AUC: {metrics_cw['test_roc_auc']:.4f} | Brier: {metrics_cw['test_brier']:.5f}")

    # Model E: Two-Head PyTorch GATv2Conv on CUDA
    print("\nTraining Model E: Two-Head PyTorch GATv2Conv on 360 graphs...")
    gat_ev_c, gat_ev_h, gat_attn_mean, gat_attn_max, gat_info = train_and_eval_gat(graphs, df, w_all)
    metrics_gat = eval_two_head_predictions(y_all[te_mask], a_all[te_mask], gat_ev_c, gat_ev_h)
    print(f"  Model E (GATv2Conv 360)     -> Test RMSE: {metrics_gat['overall_rmse']:.5f} | R2: {metrics_gat['r2']:.4f} | time={gat_info['train_seconds']}s")

    # Select best model for primary counterfactual decision boundary
    candidate_models = {
        "xgb_full": (metrics_xgb["overall_rmse"], xgb_ev_c, xgb_ev_h),
        "lgbm_full": (metrics_lgb["overall_rmse"], lgb_ev_c, lgb_ev_h),
        "gat_360": (metrics_gat["overall_rmse"], gat_ev_c, gat_ev_h),
    }
    best_model_name = min(candidate_models.keys(), key=lambda k: candidate_models[k][0])
    _, best_ev_c, best_ev_h = candidate_models[best_model_name]
    best_tabular_family = "lgbm" if metrics_lgb["overall_rmse"] <= metrics_xgb["overall_rmse"] else "xgb"

    # 4. Save test_predictions.parquet
    test_df = df.loc[te_mask].copy().reset_index(drop=True)
    test_df["propensity_p_commit"] = p_all[te_mask].astype(np.float32)
    test_df["ipw_weight"] = w_all[te_mask].astype(np.float32)
    test_df["pred_p_commit_won"] = p_cw_te
    test_df["xgb_ev_commit"] = xgb_ev_c
    test_df["xgb_ev_hold"] = xgb_ev_h
    test_df["lgbm_ev_commit"] = lgb_ev_c
    test_df["lgbm_ev_hold"] = lgb_ev_h
    test_df["nocover_ev_commit"] = nocover_ev_c
    test_df["nocover_ev_hold"] = nocover_ev_h
    test_df["gat_ev_commit"] = gat_ev_c
    test_df["gat_ev_hold"] = gat_ev_h
    test_df["gat_presser_cover_attn_mean"] = gat_attn_mean
    test_df["gat_presser_cover_attn_max"] = gat_attn_max

    test_df["ev_commit"] = best_ev_c
    test_df["ev_hold"] = best_ev_h
    test_df["advantage_commit"] = best_ev_h - best_ev_c
    test_df["optimal_action"] = (best_ev_c < best_ev_h).astype(np.int64)
    test_df["decision_aligned"] = (test_df["action"] == test_df["optimal_action"]).astype(np.int64)
    test_df["epv_saved_vs_alt"] = np.where(
        test_df["action"] == 1,
        best_ev_h - best_ev_c,
        best_ev_c - best_ev_h,
    ).astype(np.float32)

    test_pred_path = PROCESSED_DIR / "test_predictions.parquet"
    test_df.to_parquet(test_pred_path, index=False)

    # 5. Out-of-fold Player DDQ Leaderboard (5-fold match-grouped across all outfield matches)
    print("\nComputing 5-fold match-grouped OOF Player DDQ leaderboard...")
    player_ddq = compute_oof_player_ddq(df, X_full, w_all, best_tabular_family)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ddq_path = RESULTS_DIR / "player_ddq.csv"
    player_ddq.to_csv(ddq_path, index=False)

    # 6. Quantitative Summary & Tactical Sanity Checks
    print("\n" + "=" * 80)
    print("TEST-SET MODEL COMPARISON TABLE")
    print("=" * 80)
    rows_table = [
        ("Trivial Mean Baseline", metrics_trivial),
        ("Model C: XGB No-Cover (Base)", metrics_nocover),
        ("Model A: XGB Full (IPW)", metrics_xgb),
        ("Model B: LGBM Full (IPW)", metrics_lgb),
        ("Model E: GATv2Conv 360 (CUDA)", metrics_gat),
    ]
    print(f"  {'Model':<30} {'RMSE':>9} {'MAE':>9} {'CommitRMSE':>11} {'HoldRMSE':>10} {'R2':>8} {'Pearson r':>10}")
    print(f"  {'-'*30} {'-'*9} {'-'*9} {'-'*11} {'-'*10} {'-'*8} {'-'*10}")
    for name, m in rows_table:
        print(
            f"  {name:<30} {m['overall_rmse']:>9.5f} {m['overall_mae']:>9.5f} "
            f"{m['commit_rmse']:>11.5f} {m['hold_rmse']:>10.5f} {m['r2']:>8.4f} {m['pearson_r']:>10.4f}"
        )

    ablation_rmse_gain = metrics_nocover["overall_rmse"] - metrics_xgb["overall_rmse"]
    ablation_r2_gain = metrics_xgb["r2"] - metrics_nocover["r2"]
    print(f"\n  No-Cover Ablation Delta (XGB Full vs XGB No-Cover): RMSE {ablation_rmse_gain:+.6f} | R2 {ablation_r2_gain:+.4f}")
    print(f"  Best primary model selected for decision boundary : {best_model_name}")
    print(f"  Best tabular model used for 5-fold OOF DDQ        : {best_tabular_family}")

    print("\n" + "=" * 80)
    print(f"TACTICAL SANITY CHECKS (Test Split, Primary Model = {best_model_name})")
    print("=" * 80)
    tactical_summary: dict[str, Any] = {}

    print("\n  By defender_role:")
    print(f"  {'Role':<10} {'N':>6} {'ActualCommit%':>14} {'OptCommit%':>11} {'Aligned%':>10} {'MeanAdvCommit':>14}")
    tactical_summary["by_role"] = {}
    for role in OUTFIELD_ROLES:
        sub = test_df[test_df["defender_role"] == role]
        rec = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "optimal_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_advantage_commit": float(sub["advantage_commit"].mean()),
        }
        tactical_summary["by_role"][role] = rec
        print(
            f"  {role:<10} {rec['n']:>6,} {rec['actual_commit_rate']*100:>13.2f}% "
            f"{rec['optimal_commit_rate']*100:>10.2f}% {rec['alignment_rate']*100:>9.2f}% "
            f"{rec['mean_advantage_commit']:>14.5f}"
        )

    print("\n  By n_cover_goal_side (0 vs 1 vs 2+):")
    print(f"  {'CoverBin':<10} {'N':>6} {'ActualCommit%':>14} {'OptCommit%':>11} {'Aligned%':>10} {'MeanAdvCommit':>14}")
    tactical_summary["by_cover"] = {}
    cover_bins = [
        ("0", test_df["n_cover_goal_side"] == 0),
        ("1", test_df["n_cover_goal_side"] == 1),
        ("2+", test_df["n_cover_goal_side"] >= 2),
    ]
    for lbl, mask in cover_bins:
        sub = test_df[mask]
        rec = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "optimal_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_advantage_commit": float(sub["advantage_commit"].mean()),
        }
        tactical_summary["by_cover"][lbl] = rec
        print(
            f"  {lbl:<10} {rec['n']:>6,} {rec['actual_commit_rate']*100:>13.2f}% "
            f"{rec['optimal_commit_rate']*100:>10.2f}% {rec['alignment_rate']*100:>9.2f}% "
            f"{rec['mean_advantage_commit']:>14.5f}"
        )

    print("\n  By pitch_zone:")
    print(f"  {'Zone':<12} {'N':>6} {'ActualCommit%':>14} {'OptCommit%':>11} {'Aligned%':>10} {'MeanAdvCommit':>14}")
    tactical_summary["by_zone"] = {}
    for zone in PITCH_ZONES:
        sub = test_df[test_df["pitch_zone"] == zone]
        rec = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "optimal_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_advantage_commit": float(sub["advantage_commit"].mean()),
        }
        tactical_summary["by_zone"][zone] = rec
        print(
            f"  {zone:<12} {rec['n']:>6,} {rec['actual_commit_rate']*100:>13.2f}% "
            f"{rec['optimal_commit_rate']*100:>10.2f}% {rec['alignment_rate']*100:>9.2f}% "
            f"{rec['mean_advantage_commit']:>14.5f}"
        )

    # Defender Leaderboard (CB/FB/WB/CDM, >= 30 engagements)
    def_ddq = player_ddq[player_ddq["primary_role"].isin(DEFENDER_LEADERBOARD_ROLES)].reset_index(drop=True)
    print("\n" + "=" * 80)
    print(f"PLAYER DDQ LEADERBOARD (CB / FB/WB / CDM, n_engagements >= 30 | {len(def_ddq)} defenders, {len(player_ddq)} total outfield)")
    print("=" * 80)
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
    print("\n  --- Top 10 Defenders by Mean DDQ EPV Saved ---")
    print(def_ddq[disp_cols].head(10).to_string(index=False))

    print("\n  --- Bottom 10 Defenders by Mean DDQ EPV Saved ---")
    print(def_ddq[disp_cols].tail(10).to_string(index=False))

    # Save full metrics JSON
    elapsed = time.time() - t_start
    metrics_payload = {
        "seed": SEED,
        "device": str(DEVICE),
        "n_outfield_engagements": int(len(df)),
        "n_excluded_gk_other": n_excluded_gk,
        "split_counts": {
            "train": int(tr_mask.sum()),
            "val": int(va_mask.sum()),
            "test": int(te_mask.sum()),
        },
        "n_base_features": len(base_cols),
        "n_full_features": len(full_cols),
        "propensity": prop_metrics,
        "commit_success": metrics_cw,
        "models_test": {
            "trivial_mean": metrics_trivial,
            "model_c_xgb_nocover": metrics_nocover,
            "model_a_xgb_full": metrics_xgb,
            "model_b_lgbm_full": metrics_lgb,
            "model_e_gat_360": metrics_gat,
        },
        "ablation_xgb_full_vs_nocover": {
            "rmse_improvement": float(ablation_rmse_gain),
            "r2_improvement": float(ablation_r2_gain),
        },
        "gat_training": gat_info,
        "best_primary_model": best_model_name,
        "best_tabular_oof_model": best_tabular_family,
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
