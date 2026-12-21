"""Session 6 (v2 Final): Unified Counterfactual & Causal Modeling Suite.

Consolidates the full v2 pipeline on data/processed/engagements.parquet (63,515 outfield rows,
strict presser attribution, 69 cols) and data/processed/graphs.pt (10-d nodes, 6-d edges):
  - Step A: Propensity P(Commit | s) + Stabilized IPW + Kish ESS & Covariate |SMD| balance
  - Step B: 9-model Outcome Benchmark on delta_epv_6s (Trivial, XGB No-Cover, XGB Full,
            LightGBM Full, CatBoost Full, GATv2Conv-MSE on CUDA, Hybrid GAT+XGB,
            2-Way Commit-Won Decomposed, 4-Outcome Decomposed, Val-Weighted Ensemble)
  - Step C: Dedicated Causal Learners (Doubly Robust DR/AIPW Learner & Nie-Wager R-Learner)
  - Step D: AIPW Off-Policy Value Evaluation & Val-Optimal Threshold Sweep + Bootstrap CIs
  - Step E: 1,000-Resample Match-Level Block Bootstrap Significance, Multi-Horizon (3s/6s/10s)
            Sensitivity, and Leave-One-Tournament-Out (Train 3 tournaments -> Test Euro 2024)
  - Step F: Zero-Leakage 5-Fold OOF Defender DDQ with Empirical Bayes Shrinkage

Exports:
  - models/gat_mse_commit_contain.pt, models/xgb_full_*.json, etc. (ignored by Git)
  - data/processed/test_predictions.parquet (ignored by Git)
  - results/player_ddq.csv (tracked by Git)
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
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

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
    "def_score_diff",
    "is_leading",
    "is_trailing",
    "minute",
    "period",
    "prev_dx",
    "prev_dy",
    "prev_speed_proxy",
    "attack_progressing",
    "presser_goal_side",
    "presser_closing_cos",
    "dist_presser_to_goal_line_ray",
]

COVER_360_COLS = [
    # v1 11 cover features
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
    # v2 11 tactical 360 features
    "n_blocked_pass_lanes",
    "frac_blocked_pass_lanes",
    "def_compactness_std",
    "def_line_depth_x",
    "presser_ahead_of_line",
    "local_def_10m",
    "local_att_10m",
    "local_num_adv_10m",
    "local_def_15m",
    "att_forward_space",
    "cover_density_per_1000sqm",
]

SMD_COVARIATES = [
    "epv_before",
    "ball_dist_to_def_goal",
    "n_cover_goal_side",
    "nearest_cover_dist",
    "dist_presser_to_ball",
    "presser_closing_cos",
    "local_num_adv_10m",
    "frac_blocked_pass_lanes",
]


# ---------------------------------------------------------------------------
# Feature Matrix & Evaluation Helpers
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
    base_df = pd.concat([df[BASE_NUMERIC_COLS].astype(np.float32), role_dummies, zone_dummies], axis=1)
    full_df = pd.concat([base_df, df[COVER_360_COLS].astype(np.float32)], axis=1)
    return base_df, full_df, list(base_df.columns), list(full_df.columns)


def eval_two_head(
    y_true: np.ndarray,
    action: np.ndarray,
    ev_commit: np.ndarray,
    ev_hold: np.ndarray,
) -> dict[str, float]:
    y_pred = np.where(action == 1, ev_commit, ev_hold)
    mc = action == 1
    mh = action == 0
    return {
        "overall_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "overall_mae": float(mean_absolute_error(y_true, y_pred)),
        "commit_rmse": float(np.sqrt(mean_squared_error(y_true[mc], y_pred[mc]))),
        "hold_rmse": float(np.sqrt(mean_squared_error(y_true[mh], y_pred[mh]))),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0,
    }


def compute_smd(x: np.ndarray, a: np.ndarray, w: np.ndarray | None = None) -> float:
    m1 = a == 1
    m0 = a == 0
    if w is None:
        mu1, mu0 = float(np.mean(x[m1])), float(np.mean(x[m0]))
        v1, v0 = float(np.var(x[m1])), float(np.var(x[m0]))
    else:
        w1, w0 = w[m1], w[m0]
        mu1 = float(np.average(x[m1], weights=w1))
        mu0 = float(np.average(x[m0], weights=w0))
        v1 = float(np.average((x[m1] - mu1) ** 2, weights=w1))
        v0 = float(np.average((x[m0] - mu0) ** 2, weights=w0))
    pooled_sd = np.sqrt(0.5 * (v1 + v0))
    return float(abs(mu1 - mu0) / max(pooled_sd, 1e-8))


def kish_ess(w: np.ndarray) -> float:
    return float((np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-12))


# ---------------------------------------------------------------------------
# Step A: Propensity Model + Stabilized IPW + Balance Diagnostics
# ---------------------------------------------------------------------------
def train_propensity_and_balance(
    df: pd.DataFrame,
    X_full: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    a_all = df["action"].to_numpy(dtype=np.int64)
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
        X_full.loc[tr_mask],
        a_all[tr_mask],
        eval_set=[(X_full.loc[va_mask], a_all[va_mask])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    p_va_raw = np.clip(prop_clf.predict_proba(X_full.loc[va_mask])[:, 1], 1e-6, 1.0 - 1e-6)
    logit_va = np.log(p_va_raw / (1.0 - p_va_raw)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, random_state=SEED)
    calibrator.fit(logit_va, a_all[va_mask])

    def predict_cal(X: pd.DataFrame) -> np.ndarray:
        pr = np.clip(prop_clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        lg = np.log(pr / (1.0 - pr)).reshape(-1, 1)
        return calibrator.predict_proba(lg)[:, 1]

    p_all = predict_cal(X_full).astype(np.float32)
    p_te = p_all[te_mask]

    p_bar = float(np.mean(a_all[tr_mask]))
    p_clip = np.clip(p_all, 0.05, 0.95)
    w_all = np.where(a_all == 1, p_bar / p_clip, (1.0 - p_bar) / (1.0 - p_clip))
    w_all = np.clip(w_all, 0.2, 5.0).astype(np.float32)

    # Kish ESS & |SMD| before vs after IPW on train
    a_tr = a_all[tr_mask]
    w_tr = w_all[tr_mask]
    ess_c = kish_ess(w_tr[a_tr == 1])
    ess_h = kish_ess(w_tr[a_tr == 0])
    n_c = int(np.sum(a_tr == 1))
    n_h = int(np.sum(a_tr == 0))

    smd_table: dict[str, dict[str, float]] = {}
    for col in SMD_COVARIATES:
        vals = df.loc[tr_mask, col].to_numpy(dtype=np.float64)
        smd_before = compute_smd(vals, a_tr, None)
        smd_after = compute_smd(vals, a_tr, w_tr)
        smd_table[col] = {"before": smd_before, "after": smd_after}

    metrics = {
        "test_roc_auc": float(roc_auc_score(a_all[te_mask], p_te)),
        "test_brier": float(brier_score_loss(a_all[te_mask], p_te)),
        "train_commit_rate": p_bar,
        "ipw_min": float(np.min(w_all)),
        "ipw_mean": float(np.mean(w_all)),
        "ipw_max": float(np.max(w_all)),
        "kish_ess_commit": ess_c,
        "kish_ess_commit_pct": float(ess_c / max(n_c, 1) * 100.0),
        "kish_ess_hold": ess_h,
        "kish_ess_hold_pct": float(ess_h / max(n_h, 1) * 100.0),
        "smd_before_mean": float(np.mean([v["before"] for v in smd_table.values()])),
        "smd_after_mean": float(np.mean([v["after"] for v in smd_table.values()])),
        "smd_by_covariate": smd_table,
    }
    return p_all, w_all, metrics


# ---------------------------------------------------------------------------
# Tabular Outcome Trainers (XGBoost, LightGBM, CatBoost, Decomposed)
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
    mc, mh = xgb.XGBRegressor(**params), xgb.XGBRegressor(**params)
    tr_c, va_c = a_tr == 1, a_va == 1
    mc.fit(X_tr.loc[tr_c], y_tr[tr_c], sample_weight=w_tr[tr_c], eval_set=[(X_va.loc[va_c], y_va[va_c])], verbose=False)
    tr_h, va_h = a_tr == 0, a_va == 0
    mh.fit(X_tr.loc[tr_h], y_tr[tr_h], sample_weight=w_tr[tr_h], eval_set=[(X_va.loc[va_h], y_va[va_h])], verbose=False)
    return mc, mh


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
    mc, mh = lgb.LGBMRegressor(**params), lgb.LGBMRegressor(**params)
    tr_c, va_c = a_tr == 1, a_va == 1
    mc.fit(X_tr.loc[tr_c], y_tr[tr_c], sample_weight=w_tr[tr_c], eval_set=[(X_va.loc[va_c], y_va[va_c])], callbacks=[lgb.early_stopping(50, verbose=False)])
    tr_h, va_h = a_tr == 0, a_va == 0
    mh.fit(X_tr.loc[tr_h], y_tr[tr_h], sample_weight=w_tr[tr_h], eval_set=[(X_va.loc[va_h], y_va[va_h])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return mc, mh


def train_two_head_catboost(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    a_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    a_va: np.ndarray,
) -> tuple[Any, Any]:
    params = dict(
        iterations=1500,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=5.0,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=SEED,
        verbose=0,
        thread_count=-1,
    )
    mc, mh = CatBoostRegressor(**params), CatBoostRegressor(**params)
    tr_c, va_c = a_tr == 1, a_va == 1
    mc.fit(X_tr.loc[tr_c], y_tr[tr_c], sample_weight=w_tr[tr_c], eval_set=(X_va.loc[va_c], y_va[va_c]), early_stopping_rounds=60, verbose=False)
    tr_h, va_h = a_tr == 0, a_va == 0
    mh.fit(X_tr.loc[tr_h], y_tr[tr_h], sample_weight=w_tr[tr_h], eval_set=(X_va.loc[va_h], y_va[va_h]), early_stopping_rounds=60, verbose=False)
    return mc, mh


def train_2way_decomposed_commit(
    X_tr: pd.DataFrame, y_tr: np.ndarray, a_tr: np.ndarray, cw_tr: np.ndarray, w_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray, a_va: np.ndarray, cw_va: np.ndarray,
    X_te: pd.DataFrame, a_te: np.ndarray, cw_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    tr_c, va_c, te_c = a_tr == 1, a_va == 1, a_te == 1
    clf = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.03, max_depth=5, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=2.0,
        eval_metric="logloss", early_stopping_rounds=50, tree_method="hist",
        random_state=SEED, n_jobs=-1,
    )
    clf.fit(X_tr.loc[tr_c], cw_tr[tr_c], eval_set=[(X_va.loc[va_c], cw_va[va_c])], verbose=False)
    p_va = clf.predict_proba(X_va)[:, 1].astype(np.float32)
    p_te = clf.predict_proba(X_te)[:, 1].astype(np.float32)

    params = get_xgb_reg_params()
    m_win, m_lost = xgb.XGBRegressor(**params), xgb.XGBRegressor(**params)
    m_win.fit(X_tr.loc[tr_c & (cw_tr == 1)], y_tr[tr_c & (cw_tr == 1)], sample_weight=w_tr[tr_c & (cw_tr == 1)], eval_set=[(X_va.loc[va_c & (cw_va == 1)], y_va[va_c & (cw_va == 1)])], verbose=False)
    m_lost.fit(X_tr.loc[tr_c & (cw_tr == 0)], y_tr[tr_c & (cw_tr == 0)], sample_weight=w_tr[tr_c & (cw_tr == 0)], eval_set=[(X_va.loc[va_c & (cw_va == 0)], y_va[va_c & (cw_va == 0)])], verbose=False)

    ev_va = p_va * m_win.predict(X_va).astype(np.float32) + (1.0 - p_va) * m_lost.predict(X_va).astype(np.float32)
    ev_te = p_te * m_win.predict(X_te).astype(np.float32) + (1.0 - p_te) * m_lost.predict(X_te).astype(np.float32)

    cw_metrics = {
        "test_roc_auc": float(roc_auc_score(cw_te[te_c], p_te[te_c])),
        "test_brier": float(brier_score_loss(cw_te[te_c], p_te[te_c])),
        "n_test_commits": int(te_c.sum()),
    }
    return ev_va, ev_te, p_te, cw_metrics


def train_4outcome_decomposed(
    df: pd.DataFrame,
    X_full: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    w_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Model H: 4-Outcome Decomposed Model per action a in {0, 1}.

    Classes: 0=turnover (exact delta_epv = -epv_before), 1=progression, 2=foul, 3=shot.
    Predicts sum_k P(k | s, a) * E[delta_epv | s, a, k].
    """
    y_cls = np.zeros(len(df), dtype=np.int64)
    y_cls[df["y_progression"].to_numpy() == 1] = 1
    y_cls[df["y_foul"].to_numpy() == 1] = 2
    y_cls[df["y_shot"].to_numpy() == 1] = 3

    y_all = df["delta_epv_6s"].to_numpy(dtype=np.float32)
    a_all = df["action"].to_numpy(dtype=np.int64)
    epv_b = df["epv_before"].to_numpy(dtype=np.float32)

    X_va = X_full.loc[va_mask]
    X_te = X_full.loc[te_mask]
    epv_b_va = epv_b[va_mask]
    epv_b_te = epv_b[te_mask]

    out_va: dict[int, np.ndarray] = {}
    out_te: dict[int, np.ndarray] = {}

    for act in (1, 0):
        tr_a = tr_mask & (a_all == act)
        va_a = va_mask & (a_all == act)

        clf = xgb.XGBClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=5, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=2.0,
            objective="multi:softprob", num_class=4, eval_metric="mlogloss",
            early_stopping_rounds=50, tree_method="hist", random_state=SEED, n_jobs=-1,
        )
        clf.fit(
            X_full.loc[tr_a], y_cls[tr_a],
            sample_weight=w_all[tr_a],
            eval_set=[(X_full.loc[va_a], y_cls[va_a])],
            verbose=False,
        )
        probs_va = clf.predict_proba(X_va)  # [N_va, 4]
        probs_te = clf.predict_proba(X_te)  # [N_te, 4]

        # Class 0 (turnover): exact delta_epv = -epv_before
        ev_va = probs_va[:, 0] * (-epv_b_va)
        ev_te = probs_te[:, 0] * (-epv_b_te)

        # Classes 1, 2, 3: conditional regressors
        reg_params = get_xgb_reg_params()
        reg_params["min_child_weight"] = 15
        for k in (1, 2, 3):
            tr_k = tr_a & (y_cls == k)
            va_k = va_a & (y_cls == k)
            if tr_k.sum() >= 30 and va_k.sum() >= 10:
                reg = xgb.XGBRegressor(**reg_params)
                reg.fit(
                    X_full.loc[tr_k], y_all[tr_k],
                    sample_weight=w_all[tr_k],
                    eval_set=[(X_full.loc[va_k], y_all[va_k])],
                    verbose=False,
                )
                ev_va += probs_va[:, k] * reg.predict(X_va)
                ev_te += probs_te[:, k] * reg.predict(X_te)
            else:
                mean_k = float(y_all[tr_k].mean()) if tr_k.sum() > 0 else 0.0
                ev_va += probs_va[:, k] * mean_k
                ev_te += probs_te[:, k] * mean_k

        out_va[act] = ev_va.astype(np.float32)
        out_te[act] = ev_te.astype(np.float32)

    return out_va[1], out_va[0], out_te[1], out_te[0]


# ---------------------------------------------------------------------------
# Model E: v2 Two-Head PyTorch GATv2Conv-MSE (10-d node, 6-d edge, CUDA)
# ---------------------------------------------------------------------------
class TwoHeadCommitContainGATv2(nn.Module):
    def __init__(
        self,
        in_channels: int = 10,
        edge_dim: int = 6,
        ctx_dim: int = 9,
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

    def forward(self, data: Data, return_extras: bool = False) -> Any:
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


def train_and_extract_gat_mse(
    graphs: list[Data],
    df: pd.DataFrame,
    w_all: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    tr_mask = (df["split"] == "train").to_numpy()
    cont_raw = df[["epv_before", "prev_dx", "prev_dy", "def_score_diff"]].to_numpy(dtype=np.float32)
    mu = cont_raw[tr_mask].mean(axis=0)
    sd = np.where(cont_raw[tr_mask].std(axis=0) > 1e-6, cont_raw[tr_mask].std(axis=0), 1.0)
    cont_norm = (cont_raw - mu) / sd

    role_oh = np.column_stack([(df["defender_role"] == r).to_numpy(dtype=np.float32) for r in OUTFIELD_ROLES])
    ctx_all = np.hstack([cont_norm, role_oh]).astype(np.float32)  # [N, 9]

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

    model = TwoHeadCommitContainGATv2(
        in_channels=int(graphs[0].x.shape[1]),
        edge_dim=int(graphs[0].edge_attr.shape[1]),
        ctx_dim=ctx_all.shape[1],
        hidden_dim=64,
        heads=4,
        dropout=0.2,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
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
        tr_sum, tr_n = 0.0, 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            ev_c, ev_h = model(batch)
            pred = torch.where(batch.y_action == 1, ev_c, ev_h)
            loss = (mse_loss_fn(pred, batch.y_delta_epv_6s * target_scale) * batch.ipw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            bs = int(batch.num_graphs)
            tr_sum += float(loss.item()) * bs
            tr_n += bs

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                ev_c, ev_h = model(batch)
                pred = torch.where(batch.y_action == 1, ev_c, ev_h)
                loss = (mse_loss_fn(pred, batch.y_delta_epv_6s * target_scale) * batch.ipw).mean()
                bs = int(batch.num_graphs)
                va_sum += float(loss.item()) * bs
                va_n += bs

        tr_loss = tr_sum / max(tr_n, 1)
        va_loss = va_sum / max(va_n, 1)
        scheduler.step(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or patience_counter == 0:
            print(f"  [GAT-MSE Epoch {epoch:02d}/{max_epochs}] train_mse={tr_loss:.6f} | val_mse={va_loss:.6f} | lr={optimizer.param_groups[0]['lr']:.1e}")
        if patience_counter >= early_stop_patience:
            print(f"  [GAT-MSE] Early stopping at epoch {epoch} (best epoch={best_epoch})")
            break

    train_secs = time.time() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()

    ev_c_list, ev_h_list, emb_list = [], [], []
    cover_mean_list, cover_max_list, ball_attn_list = [], [], []

    with torch.no_grad():
        for batch in all_loader:
            batch = batch.to(DEVICE)
            ev_c, ev_h, h_presser, (att_edge_idx, att_alpha) = model(batch, return_extras=True)
            ev_c_list.append((ev_c / target_scale).cpu().numpy())
            ev_h_list.append((ev_h / target_scale).cpu().numpy())
            emb_list.append(h_presser.cpu().numpy())

            alpha_mh = att_alpha.mean(dim=-1).cpu().numpy()
            src_all = att_edge_idx[0].cpu().numpy()
            dst_all = att_edge_idx[1].cpu().numpy()
            x_np = batch.x.cpu().numpy()
            b_np = batch.batch.cpu().numpy()
            edge_g = b_np[dst_all]

            n_g = int(batch.num_graphs)
            is_presser_dst = x_np[dst_all, 5] > 0.5
            is_def_src = x_np[src_all, 4] > 0.5
            is_bc_src = x_np[src_all, 6] > 0.5
            not_self = src_all != dst_all
            is_goal_side_src = x_np[src_all, 0] > x_np[dst_all, 0]

            cover_mask = is_presser_dst & is_def_src & not_self & is_goal_side_src
            ball_mask = is_presser_dst & is_bc_src & not_self

            per_g_cov: list[list[float]] = [[] for _ in range(n_g)]
            per_g_ball: list[list[float]] = [[] for _ in range(n_g)]
            for ei in np.nonzero(cover_mask)[0]:
                per_g_cov[int(edge_g[ei])].append(float(alpha_mh[ei]))
            for ei in np.nonzero(ball_mask)[0]:
                per_g_ball[int(edge_g[ei])].append(float(alpha_mh[ei]))

            for vals in per_g_cov:
                cover_mean_list.append(float(np.mean(vals)) if vals else 0.0)
                cover_max_list.append(float(np.max(vals)) if vals else 0.0)
            for vals in per_g_ball:
                ball_attn_list.append(float(np.mean(vals)) if vals else 0.0)

    feats = {
        "gat_ev_commit": np.concatenate(ev_c_list).astype(np.float32),
        "gat_ev_hold": np.concatenate(ev_h_list).astype(np.float32),
        "gat_presser_emb": np.vstack(emb_list).astype(np.float32),
        "gat_mean_cover_attn": np.asarray(cover_mean_list, dtype=np.float32),
        "gat_max_cover_attn": np.asarray(cover_max_list, dtype=np.float32),
        "gat_ball_attn": np.asarray(ball_attn_list, dtype=np.float32),
    }
    info = {
        "device": str(DEVICE),
        "best_epoch": best_epoch,
        "best_val_mse_scaled": float(best_val_loss),
        "train_seconds": round(train_secs, 2),
    }
    return feats, info


# ---------------------------------------------------------------------------
# Val-Weighted Ensemble Optimizer (non-negative simplex weights on val RMSE)
# ---------------------------------------------------------------------------
def fit_simplex_weights(preds_list: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    P = np.column_stack(preds_list)  # [N, K]
    k = P.shape[1]

    def loss(w: np.ndarray) -> float:
        diff = P @ w - y_val
        return float(np.mean(diff * diff))

    res = minimize(
        loss,
        np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return (w_opt / np.sum(w_opt)).astype(np.float64)


# ---------------------------------------------------------------------------
# Step C: Dedicated Causal Learners (DR / AIPW Learner & Nie-Wager R-Learner)
# ---------------------------------------------------------------------------
def train_causal_learners(
    df: pd.DataFrame,
    X_full: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    p_all: np.ndarray,
    mu1_va: np.ndarray,
    mu0_va: np.ndarray,
) -> dict[str, Any]:
    """Train DR/AIPW Learner and R-Learner for Commit Advantage tau(s) = EV_hold(s) - EV_commit(s)."""
    X_tr = X_full.loc[tr_mask].reset_index(drop=True)
    y_tr = df.loc[tr_mask, "delta_epv_6s"].to_numpy(dtype=np.float32)
    a_tr = df.loc[tr_mask, "action"].to_numpy(dtype=np.int64)
    g_tr = df.loc[tr_mask, "match_id"].to_numpy()

    # 5-fold match-grouped OOF nuisances (mu0, mu1, e) strictly on train
    gkf = GroupKFold(n_splits=5)
    mu0_oof = np.zeros(len(X_tr), dtype=np.float32)
    mu1_oof = np.zeros(len(X_tr), dtype=np.float32)
    e_oof = np.zeros(len(X_tr), dtype=np.float32)

    for itr, iva in gkf.split(X_tr, y_tr, g_tr):
        # Propensity nuisance
        e_clf = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
        e_clf.fit(X_tr.iloc[itr], a_tr[itr])
        e_oof[iva] = np.clip(e_clf.predict_proba(X_tr.iloc[iva])[:, 1], 0.05, 0.95)

        # Outcome nuisances
        reg_p = dict(
            n_estimators=250, learning_rate=0.04, max_depth=4, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            tree_method="hist", random_state=SEED, n_jobs=-1,
        )
        m1 = xgb.XGBRegressor(**reg_p)
        m1.fit(X_tr.iloc[itr][a_tr[itr] == 1], y_tr[itr][a_tr[itr] == 1])
        mu1_oof[iva] = m1.predict(X_tr.iloc[iva])

        m0 = xgb.XGBRegressor(**reg_p)
        m0.fit(X_tr.iloc[itr][a_tr[itr] == 0], y_tr[itr][a_tr[itr] == 0])
        mu0_oof[iva] = m0.predict(X_tr.iloc[iva])

    # DR / AIPW pseudo-outcomes for Commit Advantage = EV_hold - EV_commit = Y(0) - Y(1)
    psi_dr_tr = (
        (mu0_oof - mu1_oof)
        + (1.0 - a_tr) * (y_tr - mu0_oof) / (1.0 - e_oof)
        - a_tr * (y_tr - mu1_oof) / e_oof
    )
    psi_dr_tr = np.clip(psi_dr_tr, -1.0, 1.0).astype(np.float32)

    y_va = df.loc[va_mask, "delta_epv_6s"].to_numpy(dtype=np.float32)
    a_va = df.loc[va_mask, "action"].to_numpy(dtype=np.int64)
    e_va = np.clip(p_all[va_mask], 0.05, 0.95)
    psi_dr_va = (
        (mu0_va - mu1_va)
        + (1.0 - a_va) * (y_va - mu0_va) / (1.0 - e_va)
        - a_va * (y_va - mu1_va) / e_va
    )
    psi_dr_va = np.clip(psi_dr_va, -1.0, 1.0).astype(np.float32)

    cate_params = dict(
        n_estimators=800, learning_rate=0.02, max_depth=4, min_child_weight=40,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=5.0,
        eval_metric="rmse", early_stopping_rounds=40, tree_method="hist",
        random_state=SEED, n_jobs=-1,
    )
    dr_model = xgb.XGBRegressor(**cate_params)
    dr_model.fit(X_tr, psi_dr_tr, eval_set=[(X_full.loc[va_mask], psi_dr_va)], verbose=False)
    tau_dr_va = dr_model.predict(X_full.loc[va_mask]).astype(np.float32)
    tau_dr_te = dr_model.predict(X_full.loc[te_mask]).astype(np.float32)

    # Nie & Wager R-Learner for Commit Advantage = Y(0) - Y(1)
    m_oof = e_oof * mu1_oof + (1.0 - e_oof) * mu0_oof
    a_res_tr = a_tr - e_oof
    y_res_tr = y_tr - m_oof
    w_r_tr = (a_res_tr ** 2).astype(np.float32)
    z_r_tr = np.clip(-y_res_tr / np.where(np.abs(a_res_tr) > 0.05, a_res_tr, np.sign(a_res_tr + 1e-6) * 0.05), -1.5, 1.5).astype(np.float32)

    m_va = e_va * mu1_va + (1.0 - e_va) * mu0_va
    a_res_va = a_va - e_va
    y_res_va = y_va - m_va
    w_r_va = (a_res_va ** 2).astype(np.float32)
    z_r_va = np.clip(-y_res_va / np.where(np.abs(a_res_va) > 0.05, a_res_va, np.sign(a_res_va + 1e-6) * 0.05), -1.5, 1.5).astype(np.float32)

    r_model = xgb.XGBRegressor(**cate_params)
    r_model.fit(
        X_tr, z_r_tr,
        sample_weight=w_r_tr,
        eval_set=[(X_full.loc[va_mask], z_r_va)],
        sample_weight_eval_set=[w_r_va],
        verbose=False,
    )
    tau_r_va = r_model.predict(X_full.loc[va_mask]).astype(np.float32)
    tau_r_te = r_model.predict(X_full.loc[te_mask]).astype(np.float32)

    return {
        "tau_dr_va": tau_dr_va,
        "tau_dr_te": tau_dr_te,
        "tau_r_va": tau_r_va,
        "tau_r_te": tau_r_te,
    }


# ---------------------------------------------------------------------------
# Step D: AIPW Off-Policy Value Evaluation & Match-Level Block Bootstrap
# ---------------------------------------------------------------------------
def aipw_policy_scores(
    y: np.ndarray,
    a: np.ndarray,
    pi: np.ndarray,
    mu1: np.ndarray,
    mu0: np.ndarray,
    e: np.ndarray,
) -> np.ndarray:
    """Per-sample AIPW value score for binary policy pi in {0, 1}. Lower = better defense."""
    e_c = np.clip(e, 0.05, 0.95)
    mu_pi = np.where(pi == 1, mu1, mu0)
    prob_pi = np.where(pi == 1, e_c, 1.0 - e_c)
    match_ind = (a == pi).astype(np.float64)
    return mu_pi + (match_ind / prob_pi) * (y - mu_pi)


def match_block_bootstrap_mean(
    values: np.ndarray,
    match_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(match_ids)
    # Pre-group sums and counts per match for super-fast exact block bootstrap
    m_sums = np.array([values[match_ids == m].sum() for m in uniq], dtype=np.float64)
    m_cnts = np.array([(match_ids == m).sum() for m in uniq], dtype=np.float64)
    k = len(uniq)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_means = m_sums[idx].sum(axis=1) / m_cnts[idx].sum(axis=1)
    return {
        "mean": float(np.mean(values)),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def match_block_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    match_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(match_ids)
    groups_idx = [np.nonzero(match_ids == m)[0] for m in uniq]
    k = len(uniq)

    rmses = np.empty(n_boot, dtype=np.float64)
    r2s = np.empty(n_boot, dtype=np.float64)
    rs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        draw = rng.integers(0, k, size=k)
        sel = np.concatenate([groups_idx[i] for i in draw])
        yt = y_true[sel]
        yp = y_pred[sel]
        rmses[b] = np.sqrt(np.mean((yt - yp) ** 2))
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2s[b] = 1.0 - ss_res / max(ss_tot, 1e-12)
        rs[b] = np.corrcoef(yt, yp)[0, 1] if np.std(yp) > 1e-12 else 0.0

    return {
        "rmse_ci95": [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))],
        "r2_ci95": [float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))],
        "r_ci95": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))],
        "_boot_rmse": rmses,
        "_boot_r": rs,
    }


def paired_bootstrap_test(
    boot_a: np.ndarray,
    boot_b: np.ndarray,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Paired bootstrap CI & one-sided p-value testing if A beats B."""
    diff = (boot_a - boot_b) if higher_is_better else (boot_b - boot_a)
    return {
        "mean_diff": float(np.mean(diff)),
        "ci_low": float(np.percentile(diff, 2.5)),
        "ci_high": float(np.percentile(diff, 97.5)),
        "p_value_one_sided": float(np.mean(diff <= 0.0)),
    }


# ---------------------------------------------------------------------------
# Step F: Zero-Leakage 5-Fold OOF Defender DDQ + Empirical Bayes Shrinkage
# ---------------------------------------------------------------------------
def compute_robust_oof_player_ddq(
    df: pd.DataFrame,
    X_full: pd.DataFrame,
    w_all: np.ndarray,
) -> pd.DataFrame:
    gkf = GroupKFold(n_splits=5)
    groups = df["match_id"].to_numpy()
    y = df["delta_epv_6s"].to_numpy(dtype=np.float32)
    a = df["action"].to_numpy(dtype=np.int64)

    oof_ev_c = np.zeros(len(df), dtype=np.float32)
    oof_ev_h = np.zeros(len(df), dtype=np.float32)
    oof_tau = np.zeros(len(df), dtype=np.float32)

    for fold_i, (tr_val_idx, te_idx) in enumerate(gkf.split(X_full, y, groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + fold_i)
        itr_rel, iva_rel = next(gss.split(tr_val_idx, y[tr_val_idx], groups[tr_val_idx]))
        tr_idx = tr_val_idx[itr_rel]
        va_idx = tr_val_idx[iva_rel]

        mc, mh = train_two_head_xgb(
            X_full.iloc[tr_idx], y[tr_idx], a[tr_idx], w_all[tr_idx],
            X_full.iloc[va_idx], y[va_idx], a[va_idx],
        )
        va_adv = mh.predict(X_full.iloc[va_idx]) - mc.predict(X_full.iloc[va_idx])
        tau_fold = float(np.percentile(va_adv, 80))

        oof_ev_c[te_idx] = mc.predict(X_full.iloc[te_idx]).astype(np.float32)
        oof_ev_h[te_idx] = mh.predict(X_full.iloc[te_idx]).astype(np.float32)
        oof_tau[te_idx] = tau_fold

    oof_df = df[["player_id", "player_name", "team_name", "defender_role", "action", "delta_epv_6s"]].copy()
    oof_df["calibrated_adv"] = (oof_ev_h - oof_ev_c) - oof_tau
    oof_df["optimal_action"] = (oof_df["calibrated_adv"] > 0.0).astype(np.int64)
    oof_df["decision_aligned"] = (oof_df["action"] == oof_df["optimal_action"]).astype(np.int64)
    oof_df["ddq_epv_saved"] = np.where(oof_df["action"] == 1, oof_df["calibrated_adv"], -oof_df["calibrated_adv"])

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
            std_ddq_epv_saved=("ddq_epv_saved", "std"),
            total_ddq_epv_saved=("ddq_epv_saved", "sum"),
            actual_mean_delta_epv=("delta_epv_6s", "mean"),
        )
        .merge(primary_roles, on=["player_id", "player_name", "team_name"], how="left")
    )

    agg = agg[agg["n_engagements"] >= 30].copy().reset_index(drop=True)
    agg["ddq_se"] = agg["std_ddq_epv_saved"].fillna(0.0) / np.sqrt(agg["n_engagements"])

    # Empirical Bayes Shrinkage toward primary_role prior mean
    eb_vals = np.zeros(len(agg), dtype=np.float64)
    for role in agg["primary_role"].unique():
        rmask = (agg["primary_role"] == role).to_numpy()
        sub = agg.loc[rmask]
        mu_prior = float(np.average(sub["mean_ddq_epv_saved"], weights=sub["n_engagements"]))
        var_obs = float(np.var(sub["mean_ddq_epv_saved"]))
        mean_se2 = float(np.mean(sub["ddq_se"] ** 2))
        tau2 = max(var_obs - mean_se2, 1e-8)
        shrink_w = tau2 / (tau2 + (sub["ddq_se"].to_numpy() ** 2))
        eb_vals[rmask] = shrink_w * sub["mean_ddq_epv_saved"].to_numpy() + (1.0 - shrink_w) * mu_prior

    agg["eb_ddq_epv_saved"] = eb_vals
    agg["eb_ci_low"] = agg["eb_ddq_epv_saved"] - 1.96 * agg["ddq_se"]
    agg["eb_ci_high"] = agg["eb_ddq_epv_saved"] + 1.96 * agg["ddq_se"]

    cols = [
        "player_id", "player_name", "team_name", "primary_role", "n_engagements",
        "commit_rate", "optimal_commit_rate", "alignment_rate",
        "mean_ddq_epv_saved", "eb_ddq_epv_saved", "ddq_se", "eb_ci_low", "eb_ci_high",
        "total_ddq_epv_saved", "actual_mean_delta_epv",
    ]
    return agg[cols].sort_values("eb_ddq_epv_saved", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.time()
    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"CatBoost available: {HAS_CATBOOST}")

    df = pd.read_parquet(PROCESSED_DIR / "engagements.parquet")
    graphs: list[Data] = torch.load(PROCESSED_DIR / "graphs.pt", weights_only=False)
    assert len(df) == len(graphs)

    s_tr = set(df.loc[df["split"] == "train", "match_id"].unique())
    s_va = set(df.loc[df["split"] == "val", "match_id"].unique())
    s_te = set(df.loc[df["split"] == "test", "match_id"].unique())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

    X_base, X_full, base_cols, full_cols = build_feature_matrices(df)
    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()

    y_all = df["delta_epv_6s"].to_numpy(dtype=np.float32)
    a_all = df["action"].to_numpy(dtype=np.int64)
    cw_all = df["commit_won"].to_numpy(dtype=np.int64)
    m_te = df.loc[te_mask, "match_id"].to_numpy()

    print("=" * 86)
    print("STEP A: PROPENSITY MODEL P(Commit | s) & IPW COVARIATE BALANCE")
    print("=" * 86)
    print(f"Outfield v2 rows: {len(df):,} (train={tr_mask.sum():,}, val={va_mask.sum():,}, test={te_mask.sum():,})")
    print(f"BASE_FEATURES={len(base_cols)} cols | FULL_FEATURES={len(full_cols)} cols (+{len(full_cols)-len(base_cols)} 360 cover cols)")

    p_all, w_all, prop_metrics = train_propensity_and_balance(df, X_full, tr_mask, va_mask, te_mask)
    print(f"Propensity Test ROC-AUC: {prop_metrics['test_roc_auc']:.4f} | Brier: {prop_metrics['test_brier']:.5f}")
    print(f"Kish ESS -> Commit: {prop_metrics['kish_ess_commit']:.1f} ({prop_metrics['kish_ess_commit_pct']:.1f}%) | Hold: {prop_metrics['kish_ess_hold']:.1f} ({prop_metrics['kish_ess_hold_pct']:.1f}%)")
    print(f"Mean |SMD| across 8 covariates -> Before IPW: {prop_metrics['smd_before_mean']:.4f} | After IPW: {prop_metrics['smd_after_mean']:.4f}")
    for cov, vals in prop_metrics["smd_by_covariate"].items():
        print(f"  {cov:<26} |SMD| before={vals['before']:.4f} -> after={vals['after']:.4f}")

    # -----------------------------------------------------------------------
    # STEP B: Full Outcome Benchmark on delta_epv_6s
    # -----------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("STEP B: FULL OUTCOME BENCHMARK (delta_epv_6s, Held-Out Test Split)")
    print("=" * 86)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Trivial Baseline
    mean_c = float(y_all[tr_mask & (a_all == 1)].mean())
    mean_h = float(y_all[tr_mask & (a_all == 0)].mean())
    triv_te_c = np.full(te_mask.sum(), mean_c, dtype=np.float32)
    triv_te_h = np.full(te_mask.sum(), mean_h, dtype=np.float32)

    # Model C: XGB No-Cover (Base)
    noc_c, noc_h = train_two_head_xgb(X_base.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask], X_base.loc[va_mask], y_all[va_mask], a_all[va_mask])
    noc_te_c = noc_c.predict(X_base.loc[te_mask]).astype(np.float32)
    noc_te_h = noc_h.predict(X_base.loc[te_mask]).astype(np.float32)

    # Model A: XGB Full (IPW)
    xgb_c, xgb_h = train_two_head_xgb(X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask], X_full.loc[va_mask], y_all[va_mask], a_all[va_mask])
    xgb_c.save_model(MODELS_DIR / "xgb_full_commit.json")
    xgb_h.save_model(MODELS_DIR / "xgb_full_hold.json")
    xgb_va_c, xgb_va_h = xgb_c.predict(X_full.loc[va_mask]).astype(np.float32), xgb_h.predict(X_full.loc[va_mask]).astype(np.float32)
    xgb_te_c, xgb_te_h = xgb_c.predict(X_full.loc[te_mask]).astype(np.float32), xgb_h.predict(X_full.loc[te_mask]).astype(np.float32)

    # Model B: LightGBM Full (IPW)
    lgb_c, lgb_h = train_two_head_lgbm(X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask], X_full.loc[va_mask], y_all[va_mask], a_all[va_mask])
    with open(MODELS_DIR / "lgbm_full_commit.pkl", "wb") as f:
        pickle.dump(lgb_c, f)
    with open(MODELS_DIR / "lgbm_full_hold.pkl", "wb") as f:
        pickle.dump(lgb_h, f)
    lgb_va_c, lgb_va_h = lgb_c.predict(X_full.loc[va_mask]).astype(np.float32), lgb_h.predict(X_full.loc[va_mask]).astype(np.float32)
    lgb_te_c, lgb_te_h = lgb_c.predict(X_full.loc[te_mask]).astype(np.float32), lgb_h.predict(X_full.loc[te_mask]).astype(np.float32)

    # Model G: CatBoost Full (IPW)
    if HAS_CATBOOST:
        cat_c, cat_h = train_two_head_catboost(X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask], X_full.loc[va_mask], y_all[va_mask], a_all[va_mask])
        cat_va_c, cat_va_h = cat_c.predict(X_full.loc[va_mask]).astype(np.float32), cat_h.predict(X_full.loc[va_mask]).astype(np.float32)
        cat_te_c, cat_te_h = cat_c.predict(X_full.loc[te_mask]).astype(np.float32), cat_h.predict(X_full.loc[te_mask]).astype(np.float32)
    else:
        cat_va_c = cat_va_h = cat_te_c = cat_te_h = None

    # Model E: GATv2Conv-MSE (10-d node, 6-d edge, CUDA)
    print("\nTraining Model E: v2 Two-Head GATv2Conv-MSE on CUDA...")
    gat_feats, gat_info = train_and_extract_gat_mse(graphs, df, w_all)
    gat_va_c, gat_va_h = gat_feats["gat_ev_commit"][va_mask], gat_feats["gat_ev_hold"][va_mask]
    gat_te_c, gat_te_h = gat_feats["gat_ev_commit"][te_mask], gat_feats["gat_ev_hold"][te_mask]

    # Model F: Hybrid GAT + XGB (IPW)
    pca = PCA(n_components=8, random_state=SEED)
    pca.fit(gat_feats["gat_presser_emb"][tr_mask])
    emb_pca = pca.transform(gat_feats["gat_presser_emb"]).astype(np.float32)
    gat_extra = pd.DataFrame(
        {
            "gat_mean_cover_attn": gat_feats["gat_mean_cover_attn"],
            "gat_max_cover_attn": gat_feats["gat_max_cover_attn"],
            "gat_ball_attn": gat_feats["gat_ball_attn"],
            **{f"gat_emb_pca_{k}": emb_pca[:, k] for k in range(8)},
        },
        index=df.index,
    )
    X_hybrid = pd.concat([X_full, gat_extra], axis=1)
    hyb_c, hyb_h = train_two_head_xgb(X_hybrid.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_all[tr_mask], X_hybrid.loc[va_mask], y_all[va_mask], a_all[va_mask])
    hyb_c.save_model(MODELS_DIR / "xgb_hybrid_commit.json")
    hyb_h.save_model(MODELS_DIR / "xgb_hybrid_hold.json")
    hyb_va_c, hyb_va_h = hyb_c.predict(X_hybrid.loc[va_mask]).astype(np.float32), hyb_h.predict(X_hybrid.loc[va_mask]).astype(np.float32)
    hyb_te_c, hyb_te_h = hyb_c.predict(X_hybrid.loc[te_mask]).astype(np.float32), hyb_h.predict(X_hybrid.loc[te_mask]).astype(np.float32)

    # Model H1: 2-Way Commit-Won Decomposed + XGB Hold
    d2_va_c, d2_te_c, p_cw_te, cw_metrics = train_2way_decomposed_commit(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], cw_all[tr_mask], w_all[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask], cw_all[va_mask],
        X_full.loc[te_mask], a_all[te_mask], cw_all[te_mask],
    )

    # Model H2: 4-Outcome Decomposed Model
    d4_va_c, d4_va_h, d4_te_c, d4_te_h = train_4outcome_decomposed(df, X_full, tr_mask, va_mask, te_mask, w_all)

    # Model I: Val-Weighted Ensemble (simplex weights tuned strictly on val)
    ens_names = ["xgb_full", "lgbm_full", "gat_mse", "hybrid_gat_xgb", "decomp_4out", "decomp_2way"]
    va_c_list = [xgb_va_c, lgb_va_c, gat_va_c, hyb_va_c, d4_va_c, d2_va_c]
    te_c_list = [xgb_te_c, lgb_te_c, gat_te_c, hyb_te_c, d4_te_c, d2_te_c]
    va_h_list = [xgb_va_h, lgb_va_h, gat_va_h, hyb_va_h, d4_va_h, xgb_va_h]
    te_h_list = [xgb_te_h, lgb_te_h, gat_te_h, hyb_te_h, d4_te_h, xgb_te_h]
    if HAS_CATBOOST and cat_va_c is not None:
        ens_names.append("catboost_full")
        va_c_list.append(cat_va_c)
        te_c_list.append(cat_te_c)
        va_h_list.append(cat_va_h)
        te_h_list.append(cat_te_h)

    va_c_mask = a_all[va_mask] == 1
    va_h_mask = a_all[va_mask] == 0
    w_ens_c = fit_simplex_weights([p[va_c_mask] for p in va_c_list], y_all[va_mask][va_c_mask])
    w_ens_h = fit_simplex_weights([p[va_h_mask] for p in va_h_list], y_all[va_mask][va_h_mask])

    ens_va_c = sum(w * p for w, p in zip(w_ens_c, va_c_list)).astype(np.float32)
    ens_te_c = sum(w * p for w, p in zip(w_ens_c, te_c_list)).astype(np.float32)
    ens_va_h = sum(w * p for w, p in zip(w_ens_h, va_h_list)).astype(np.float32)
    ens_te_h = sum(w * p for w, p in zip(w_ens_h, te_h_list)).astype(np.float32)

    # Collect all models for comparison & 1,000-resample match-level block bootstrap
    model_preds_te: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "trivial_mean": (triv_te_c, triv_te_h),
        "model_c_xgb_nocover": (noc_te_c, noc_te_h),
        "model_a_xgb_full": (xgb_te_c, xgb_te_h),
        "model_b_lgbm_full": (lgb_te_c, lgb_te_h),
        "model_e_gat_mse": (gat_te_c, gat_te_h),
        "model_f_hybrid_gat_xgb": (hyb_te_c, hyb_te_h),
        "model_h1_decomp_2way": (d2_te_c, xgb_te_h),
        "model_h2_decomp_4out": (d4_te_c, d4_te_h),
        "model_i_val_ensemble": (ens_te_c, ens_te_h),
    }
    if HAS_CATBOOST and cat_te_c is not None:
        model_preds_te["model_g_catboost_full"] = (cat_te_c, cat_te_h)

    model_metrics: dict[str, dict[str, Any]] = {}
    boot_cache: dict[str, dict[str, Any]] = {}
    y_te = y_all[te_mask]
    a_te = a_all[te_mask]

    for key, (pc, ph) in model_preds_te.items():
        m = eval_two_head(y_te, a_te, pc, ph)
        yp = np.where(a_te == 1, pc, ph)
        b = match_block_bootstrap_metrics(y_te, yp, m_te, n_boot=1000, seed=SEED)
        m["rmse_ci95"] = b["rmse_ci95"]
        m["r2_ci95"] = b["r2_ci95"]
        m["r_ci95"] = b["r_ci95"]
        model_metrics[key] = m
        boot_cache[key] = b

    display_order = [
        ("Trivial Mean Baseline", "trivial_mean"),
        ("Model C: XGB No-Cover (Base)", "model_c_xgb_nocover"),
        ("Model A: XGB Full (IPW)", "model_a_xgb_full"),
        ("Model B: LightGBM Full (IPW)", "model_b_lgbm_full"),
        *( [("Model G: CatBoost Full (IPW)", "model_g_catboost_full")] if HAS_CATBOOST else [] ),
        ("Model E: GATv2Conv-MSE (CUDA)", "model_e_gat_mse"),
        ("Model F: Hybrid GAT+XGB (IPW)", "model_f_hybrid_gat_xgb"),
        ("Model H1: 2-Way Decomp Commit", "model_h1_decomp_2way"),
        ("Model H2: 4-Outcome Decomposed", "model_h2_decomp_4out"),
        ("Model I: Val-Weighted Ensemble", "model_i_val_ensemble"),
    ]
    print(f"\n  {'Model':<32} {'RMSE':>8} {'MAE':>8} {'CommitRMSE':>10} {'HoldRMSE':>9} {'R2':>8} {'Pearson r':>10} {'r 95% CI':>18}")
    print(f"  {'-'*32} {'-'*8} {'-'*8} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*18}")
    for lbl, key in display_order:
        m = model_metrics[key]
        ci = m["r_ci95"]
        print(
            f"  {lbl:<32} {m['overall_rmse']:>8.5f} {m['overall_mae']:>8.5f} "
            f"{m['commit_rmse']:>10.5f} {m['hold_rmse']:>9.5f} {m['r2']:>8.4f} "
            f"{m['pearson_r']:>10.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
        )

    print("\n  Ensemble Weights (Commit head):", {n: round(float(w), 3) for n, w in zip(ens_names, w_ens_c)})
    print("  Ensemble Weights (Hold head)  :", {n: round(float(w), 3) for n, w in zip(ens_names, w_ens_h)})

    # Paired Bootstrap Significance Tests
    sig_xgb_vs_noc = {
        "rmse_improvement": paired_bootstrap_test(boot_cache["model_a_xgb_full"]["_boot_rmse"], boot_cache["model_c_xgb_nocover"]["_boot_rmse"], higher_is_better=False),
        "r_improvement": paired_bootstrap_test(boot_cache["model_a_xgb_full"]["_boot_r"], boot_cache["model_c_xgb_nocover"]["_boot_r"], higher_is_better=True),
    }
    sig_ens_vs_noc = {
        "rmse_improvement": paired_bootstrap_test(boot_cache["model_i_val_ensemble"]["_boot_rmse"], boot_cache["model_c_xgb_nocover"]["_boot_rmse"], higher_is_better=False),
        "r_improvement": paired_bootstrap_test(boot_cache["model_i_val_ensemble"]["_boot_r"], boot_cache["model_c_xgb_nocover"]["_boot_r"], higher_is_better=True),
    }
    print("\n  Paired Match-Block Bootstrap (1,000 resamples):")
    print(f"    XGB Full vs No-Cover -> dRMSE={sig_xgb_vs_noc['rmse_improvement']['mean_diff']:+.6f} (p={sig_xgb_vs_noc['rmse_improvement']['p_value_one_sided']:.4f}) | dr={sig_xgb_vs_noc['r_improvement']['mean_diff']:+.4f} (p={sig_xgb_vs_noc['r_improvement']['p_value_one_sided']:.4f})")
    print(f"    Ensemble vs No-Cover -> dRMSE={sig_ens_vs_noc['rmse_improvement']['mean_diff']:+.6f} (p={sig_ens_vs_noc['rmse_improvement']['p_value_one_sided']:.4f}) | dr={sig_ens_vs_noc['r_improvement']['mean_diff']:+.4f} (p={sig_ens_vs_noc['r_improvement']['p_value_one_sided']:.4f})")

    # -----------------------------------------------------------------------
    # STEP C: Dedicated Causal Learners (DR / AIPW & R-Learner)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("STEP C: CAUSAL LEARNERS (DR / AIPW LEARNER & NIE-WAGER R-LEARNER)")
    print("=" * 86)
    causal = train_causal_learners(df, X_full, tr_mask, va_mask, te_mask, p_all, ens_va_c, ens_va_h)
    tau_ens_va = ens_va_h - ens_va_c
    tau_ens_te = ens_te_h - ens_te_c
    tau_dr_va, tau_dr_te = causal["tau_dr_va"], causal["tau_dr_te"]
    tau_r_va, tau_r_te = causal["tau_r_va"], causal["tau_r_te"]

    corr_ens_dr = float(pearsonr(tau_ens_te, tau_dr_te)[0])
    corr_ens_r = float(pearsonr(tau_ens_te, tau_r_te)[0])
    corr_dr_r = float(pearsonr(tau_dr_te, tau_r_te)[0])
    sp_ens_dr = float(spearmanr(tau_ens_te, tau_dr_te)[0])
    sp_ens_r = float(spearmanr(tau_ens_te, tau_r_te)[0])
    print(f"  Test CATE Correlation -> Ensemble vs DR: r={corr_ens_dr:.4f} (rho={sp_ens_dr:.4f}) | Ensemble vs R: r={corr_ens_r:.4f} (rho={sp_ens_r:.4f}) | DR vs R: r={corr_dr_r:.4f}")

    # -----------------------------------------------------------------------
    # STEP D: AIPW Off-Policy Value Evaluation & Val Threshold Sweep
    # -----------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("STEP D: AIPW OFF-POLICY VALUE EVALUATION (Lower delta_epv = Better Defense)")
    print("=" * 86)
    y_va = y_all[va_mask]
    a_va = a_all[va_mask]
    e_va = p_all[va_mask]
    e_te = p_all[te_mask]

    sweep_candidates = [
        ("tau=0.0", 0.0),
        ("val_P50", float(np.percentile(tau_ens_va, 50))),
        ("val_P60", float(np.percentile(tau_ens_va, 60))),
        ("val_P70", float(np.percentile(tau_ens_va, 70))),
        ("val_P80", float(np.percentile(tau_ens_va, 80))),
        ("val_P85", float(np.percentile(tau_ens_va, 85))),
        ("val_P90", float(np.percentile(tau_ens_va, 90))),
    ]
    val_sweep_results: list[dict[str, Any]] = []
    best_val_tau_name = ""
    best_val_tau = 0.0
    best_val_aipw = float("inf")
    for name, thr in sweep_candidates:
        pi_va = (tau_ens_va > thr).astype(np.int64)
        v_va = float(np.mean(aipw_policy_scores(y_va, a_va, pi_va, ens_va_c, ens_va_h, e_va)))
        val_sweep_results.append({"name": name, "tau": thr, "val_commit_rate": float(pi_va.mean()), "val_aipw_epv": v_va})
        if v_va < best_val_aipw:
            best_val_aipw = v_va
            best_val_tau_name = name
            best_val_tau = thr

    tau_val_p80 = float(np.percentile(tau_ens_va, 80))
    tau_dr_p80 = float(np.percentile(tau_dr_va, 80))
    tau_r_p80 = float(np.percentile(tau_r_va, 80))

    print(f"  Val AIPW Threshold Sweep -> Best={best_val_tau_name} (tau={best_val_tau:.5f}, val_AIPW={best_val_aipw:.5f})")

    policies_te = {
        "Always Commit": np.ones(len(y_te), dtype=np.int64),
        "Always Hold": np.zeros(len(y_te), dtype=np.int64),
        "Observed Defender Policy": a_te,
        f"Our Policy (Val-Opt AIPW {best_val_tau_name})": (tau_ens_te > best_val_tau).astype(np.int64),
        "Our Policy (Val-P80 Calibrated)": (tau_ens_te > tau_val_p80).astype(np.int64),
        "DR-Learner Policy (Val-P80)": (tau_dr_te > tau_dr_p80).astype(np.int64),
        "R-Learner Policy (Val-P80)": (tau_r_te > tau_r_p80).astype(np.int64),
    }

    offpolicy_results: dict[str, Any] = {}
    print(f"\n  {'Policy':<36} {'Commit%':>8} {'Test AIPW EPV':>14} {'95% Match-Block CI':>22}")
    print(f"  {'-'*36} {'-'*8} {'-'*14} {'-'*22}")
    for pname, pi_te in policies_te.items():
        if pname == "Observed Defender Policy":
            scores = y_te.astype(np.float64)
        else:
            scores = aipw_policy_scores(y_te, a_te, pi_te, ens_te_c, ens_te_h, e_te)
        bs = match_block_bootstrap_mean(scores, m_te, n_boot=1000, seed=SEED)
        offpolicy_results[pname] = {
            "commit_rate": float(pi_te.mean()),
            **bs,
        }
        print(f"  {pname:<36} {pi_te.mean()*100:>7.2f}% {bs['mean']:>14.5f} [{bs['ci_low']:>+.5f}, {bs['ci_high']:>+.5f}]")

    # -----------------------------------------------------------------------
    # STEP E: Multi-Horizon Sensitivity (3s/6s/10s) & Leave-One-Tournament-Out (Euro 2024)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("STEP E: MULTI-HORIZON SENSITIVITY (3s/6s/10s) & LOTO (UNSEEN EURO 2024)")
    print("=" * 86)
    horizon_results: dict[str, Any] = {}
    for h_lbl, col in [("3s", "delta_epv_3s"), ("6s", "delta_epv_6s"), ("10s", "delta_epv_10s")]:
        yh = df[col].to_numpy(dtype=np.float32)
        mc_b, mh_b = train_two_head_xgb(X_base.loc[tr_mask], yh[tr_mask], a_all[tr_mask], w_all[tr_mask], X_base.loc[va_mask], yh[va_mask], a_all[va_mask])
        mc_f, mh_f = train_two_head_xgb(X_full.loc[tr_mask], yh[tr_mask], a_all[tr_mask], w_all[tr_mask], X_full.loc[va_mask], yh[va_mask], a_all[va_mask])
        mb = eval_two_head(yh[te_mask], a_te, mc_b.predict(X_base.loc[te_mask]), mh_b.predict(X_base.loc[te_mask]))
        mf = eval_two_head(yh[te_mask], a_te, mc_f.predict(X_full.loc[te_mask]), mh_f.predict(X_full.loc[te_mask]))
        horizon_results[h_lbl] = {"xgb_nocover": mb, "xgb_full": mf, "rmse_gain": mb["overall_rmse"] - mf["overall_rmse"], "r_gain": mf["pearson_r"] - mb["pearson_r"]}
        print(f"  Horizon {h_lbl:<3} -> No-Cover RMSE={mb['overall_rmse']:.5f} (r={mb['pearson_r']:.4f}) | Full RMSE={mf['overall_rmse']:.5f} (r={mf['pearson_r']:.4f}) | dRMSE={mb['overall_rmse']-mf['overall_rmse']:+.5f}")

    # Leave-One-Tournament-Out: Train on Euro 2020 + WC 2022 + WWC 2023 -> Test on UEFA Euro 2024
    loto_te_mask = ((df["competition"] == "UEFA Euro") & (df["season"] == "2024")).to_numpy()
    loto_trval_idx = np.nonzero(~loto_te_mask)[0]
    gss_loto = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    itr_l, iva_l = next(gss_loto.split(loto_trval_idx, y_all[loto_trval_idx], df.iloc[loto_trval_idx]["match_id"].to_numpy()))
    l_tr_idx, l_va_idx = loto_trval_idx[itr_l], loto_trval_idx[iva_l]

    mc_lb, mh_lb = train_two_head_xgb(X_base.iloc[l_tr_idx], y_all[l_tr_idx], a_all[l_tr_idx], w_all[l_tr_idx], X_base.iloc[l_va_idx], y_all[l_va_idx], a_all[l_va_idx])
    mc_lf, mh_lf = train_two_head_xgb(X_full.iloc[l_tr_idx], y_all[l_tr_idx], a_all[l_tr_idx], w_all[l_tr_idx], X_full.iloc[l_va_idx], y_all[l_va_idx], a_all[l_va_idx])
    loto_b = eval_two_head(y_all[loto_te_mask], a_all[loto_te_mask], mc_lb.predict(X_base.loc[loto_te_mask]), mh_lb.predict(X_base.loc[loto_te_mask]))
    loto_f = eval_two_head(y_all[loto_te_mask], a_all[loto_te_mask], mc_lf.predict(X_full.loc[loto_te_mask]), mh_lf.predict(X_full.loc[loto_te_mask]))
    loto_results = {
        "unseen_tournament": "UEFA Euro 2024",
        "n_test_matches": int(df.loc[loto_te_mask, "match_id"].nunique()),
        "n_test_rows": int(loto_te_mask.sum()),
        "xgb_nocover": loto_b,
        "xgb_full": loto_f,
        "rmse_gain": loto_b["overall_rmse"] - loto_f["overall_rmse"],
        "r_gain": loto_f["pearson_r"] - loto_b["pearson_r"],
    }
    print(f"  LOTO (Unseen Euro 2024, {loto_results['n_test_matches']} matches, {loto_results['n_test_rows']:,} rows):")
    print(f"    XGB No-Cover -> RMSE={loto_b['overall_rmse']:.5f} | R2={loto_b['r2']:.4f} | r={loto_b['pearson_r']:.4f}")
    print(f"    XGB Full     -> RMSE={loto_f['overall_rmse']:.5f} | R2={loto_f['r2']:.4f} | r={loto_f['pearson_r']:.4f} (dRMSE={loto_results['rmse_gain']:+.5f}, dr={loto_results['r_gain']:+.4f})")

    # -----------------------------------------------------------------------
    # Save test_predictions.parquet & Tactical Sanity Checks
    # -----------------------------------------------------------------------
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
    test_df["gat_ev_commit"] = gat_te_c
    test_df["gat_ev_hold"] = gat_te_h
    test_df["hybrid_ev_commit"] = hyb_te_c
    test_df["hybrid_ev_hold"] = hyb_te_h
    test_df["decomp_4out_ev_commit"] = d4_te_c
    test_df["decomp_4out_ev_hold"] = d4_te_h
    test_df["gat_mean_cover_attn"] = gat_feats["gat_mean_cover_attn"][te_mask]
    test_df["gat_max_cover_attn"] = gat_feats["gat_max_cover_attn"][te_mask]
    test_df["gat_ball_attn"] = gat_feats["gat_ball_attn"][te_mask]
    test_df["tau_dr"] = tau_dr_te
    test_df["tau_r"] = tau_r_te

    test_df["ev_commit"] = ens_te_c
    test_df["ev_hold"] = ens_te_h
    test_df["advantage_commit"] = tau_ens_te
    test_df["tau_val_p80"] = tau_val_p80
    test_df["calibrated_adv"] = tau_ens_te - tau_val_p80
    test_df["optimal_action"] = (test_df["calibrated_adv"] > 0.0).astype(np.int64)
    test_df["decision_aligned"] = (test_df["action"] == test_df["optimal_action"]).astype(np.int64)
    test_df["ddq_epv_saved"] = np.where(test_df["action"] == 1, test_df["calibrated_adv"], -test_df["calibrated_adv"]).astype(np.float32)

    test_pred_path = PROCESSED_DIR / "test_predictions.parquet"
    test_df.to_parquet(test_pred_path, index=False)

    tactical_summary: dict[str, Any] = {"by_role": {}, "by_cover": {}, "by_zone": {}}
    print("\n" + "=" * 86)
    print("TACTICAL SANITY CHECKS (Test Split, Primary=Val-Weighted Ensemble, tau=val_P80)")
    print("=" * 86)
    for role in OUTFIELD_ROLES:
        sub = test_df[test_df["defender_role"] == role]
        tactical_summary["by_role"][role] = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "calibrated_opt_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_calibrated_adv": float(sub["calibrated_adv"].mean()),
        }
    for lbl, mask in [("0", test_df["n_cover_goal_side"] == 0), ("1", test_df["n_cover_goal_side"] == 1), ("2+", test_df["n_cover_goal_side"] >= 2)]:
        sub = test_df[mask]
        tactical_summary["by_cover"][lbl] = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "calibrated_opt_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_calibrated_adv": float(sub["calibrated_adv"].mean()),
        }
    for zone in PITCH_ZONES:
        sub = test_df[test_df["pitch_zone"] == zone]
        tactical_summary["by_zone"][zone] = {
            "n": int(len(sub)),
            "actual_commit_rate": float(sub["action"].mean()),
            "calibrated_opt_commit_rate": float(sub["optimal_action"].mean()),
            "alignment_rate": float(sub["decision_aligned"].mean()),
            "mean_calibrated_adv": float(sub["calibrated_adv"].mean()),
        }

    print("  By Cover (0 / 1 / 2+):", {k: f"{v['calibrated_opt_commit_rate']*100:.2f}%" for k, v in tactical_summary["by_cover"].items()})
    print("  By Zone  (C / HS / W):", {k: f"{v['calibrated_opt_commit_rate']*100:.2f}%" for k, v in tactical_summary["by_zone"].items()})
    print("  By Role              :", {k: f"{v['calibrated_opt_commit_rate']*100:.2f}%" for k, v in tactical_summary["by_role"].items()})

    # -----------------------------------------------------------------------
    # STEP F: Robust 5-Fold OOF Player DDQ with Empirical Bayes Shrinkage
    # -----------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("STEP F: ZERO-LEAKAGE 5-FOLD OOF DEFENDER DDQ + EMPIRICAL BAYES SHRINKAGE")
    print("=" * 86)
    player_ddq = compute_robust_oof_player_ddq(df, X_full, w_all)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ddq_path = RESULTS_DIR / "player_ddq.csv"
    player_ddq.to_csv(ddq_path, index=False)

    def_ddq = player_ddq[player_ddq["primary_role"].isin(DEFENDER_LEADERBOARD_ROLES)].reset_index(drop=True)
    disp = ["player_name", "team_name", "primary_role", "n_engagements", "commit_rate", "alignment_rate", "mean_ddq_epv_saved", "eb_ddq_epv_saved"]
    print("\n  --- Top 10 Defenders by Empirical Bayes DDQ ---")
    print(def_ddq[disp].head(10).to_string(index=False))
    print("\n  --- Bottom 10 Defenders by Empirical Bayes DDQ ---")
    print(def_ddq[disp].tail(10).to_string(index=False))

    # Save full metrics.json
    elapsed = time.time() - t_start
    metrics_payload = {
        "session": "6_v2_final",
        "seed": SEED,
        "device": str(DEVICE),
        "has_catboost": HAS_CATBOOST,
        "n_outfield_engagements": int(len(df)),
        "n_base_features": len(base_cols),
        "n_full_features": len(full_cols),
        "split_counts": {"train": int(tr_mask.sum()), "val": int(va_mask.sum()), "test": int(te_mask.sum())},
        "propensity": prop_metrics,
        "commit_success": cw_metrics,
        "models_test": model_metrics,
        "ensemble_weights": {
            "commit": {n: float(w) for n, w in zip(ens_names, w_ens_c)},
            "hold": {n: float(w) for n, w in zip(ens_names, w_ens_h)},
        },
        "paired_bootstrap_significance": {
            "xgb_full_vs_nocover": sig_xgb_vs_noc,
            "ensemble_vs_nocover": sig_ens_vs_noc,
        },
        "causal_learners_test": {
            "corr_ens_dr_pearson": corr_ens_dr,
            "corr_ens_dr_spearman": sp_ens_dr,
            "corr_ens_r_pearson": corr_ens_r,
            "corr_ens_r_spearman": sp_ens_r,
            "corr_dr_r_pearson": corr_dr_r,
        },
        "offpolicy_aipw_val_sweep": val_sweep_results,
        "offpolicy_aipw_test": offpolicy_results,
        "calibration": {
            "primary_model": "model_i_val_ensemble",
            "tau_val_p80": tau_val_p80,
            "tau_val_opt_aipw_name": best_val_tau_name,
            "tau_val_opt_aipw": best_val_tau,
            "test_empirical_commit_rate": float(a_te.mean()),
            "test_calibrated_opt_commit_rate_p80": float(test_df["optimal_action"].mean()),
            "test_alignment_rate_p80": float(test_df["decision_aligned"].mean()),
        },
        "horizon_sensitivity": horizon_results,
        "loto_unseen_euro_2024": loto_results,
        "tactical_sanity_test": tactical_summary,
        "gat_mse_training": {**gat_info, "pca_8d_explained_variance": float(np.sum(pca.explained_variance_ratio_))},
        "leaderboard_counts": {
            "total_outfield_players_ge30": int(len(player_ddq)),
            "defenders_cb_fb_cdm_ge30": int(len(def_ddq)),
        },
        "runtime_seconds": round(elapsed, 2),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\nSaved: {test_pred_path} ({test_pred_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Saved: {ddq_path} ({len(player_ddq)} players)")
    print(f"Saved: {RESULTS_DIR / 'metrics.json'}")
    print(f"Total runtime: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
