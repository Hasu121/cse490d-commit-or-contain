"""Session 7: Final Scientific Validation Suite.

Strict read-only validation script (does NOT modify src/1-3):
  1. Zero-Leakage 4-Tournament Leave-One-Tournament-Out (LOTO) Holdout:
     Refits a fresh 16x12 Karun Singh xT grid strictly on the 3 training tournaments
     for every fold, recomputes epv_before & delta_epv_6s cleanly from that fold's xT,
     refits propensity IPW on the 3 training tournaments, and evaluates XGB No-Cover,
     XGB Full, and Model H2 (4-Outcome Decomposed) on the unseen 4th tournament.
  2. Feature Importance (XGBoost Gain + Test Permutation Importance, n_repeats=5) &
     Leave-One-Group-Out (LOGO) 7-Group Feature Ablation on held-out test split.
  3. DDQ Ranking Stability Across 5 Distinct Model Architectures (5x5 Spearman rho
     & Kendall tau matrices).
  4. Unobserved Confounding Sensitivity Analysis (Tipping-Point Stress Test on AIPW).
  5. Stratified 30-Clip Manual Footage Verification Sample -> results/manual_label_audit_sample.csv.
  6. Exports results/final_validation_metrics.json & 300-DPI results/figures/fig6_scientific_validation.png.
"""

from __future__ import annotations

import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

RAW_ROOT = Path("data/raw/statsbomb_360")
MATCHES_DIR = RAW_ROOT / "matches"
EVENTS_DIR = RAW_ROOT / "events"
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

PITCH_X = 120.0
PITCH_Y = 80.0
XT_NX = 16
XT_NY = 12

OUTFIELD_ROLES = ["CB", "FB/WB", "CDM", "CM/AM", "ATT"]
DEFENDER_ROLES = {"CB", "FB/WB", "CDM"}
PITCH_ZONES = ["central", "half_space", "wide"]

SET_PIECE_PASS_TYPES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}
SET_PIECE_SHOT_TYPES = {"Penalty", "Free Kick", "Corner"}
WON_DUEL_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out"}
WON_INTERCEPTION_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out"}

BASE_NUMERIC_COLS = [
    "ball_x", "ball_y", "presser_x", "presser_y", "dist_presser_to_ball",
    "ball_dist_to_def_goal", "ball_angle_to_def_goal", "ball_dist_to_touchline",
    "epv_before", "counterpress", "def_score_diff", "is_leading", "is_trailing",
    "minute", "period", "prev_dx", "prev_dy", "prev_speed_proxy",
    "attack_progressing", "presser_goal_side", "presser_closing_cos",
    "dist_presser_to_goal_line_ray",
]

COVER_360_COLS = [
    "n_def_visible", "n_att_visible", "num_advantage", "n_cover_goal_side",
    "has_cover_goal_side", "nearest_cover_dist", "nearest_cover_x_diff",
    "cover_in_goal_corridor", "n_open_attackers", "nearest_att_option_dist",
    "visible_area_sqm", "n_blocked_pass_lanes", "frac_blocked_pass_lanes",
    "def_compactness_std", "def_line_depth_x", "presser_ahead_of_line",
    "local_def_10m", "local_att_10m", "local_num_adv_10m", "local_def_15m",
    "att_forward_space", "cover_density_per_1000sqm",
]

LOGO_GROUPS: dict[str, list[str]] = {
    "Game State": ["def_score_diff", "is_leading", "is_trailing", "minute", "period"],
    "Momentum & Closing": ["prev_dx", "prev_dy", "prev_speed_proxy", "attack_progressing", "presser_closing_cos"],
    "Core Teammate Cover": [
        "n_cover_goal_side", "has_cover_goal_side", "nearest_cover_dist",
        "nearest_cover_x_diff", "cover_in_goal_corridor", "cover_density_per_1000sqm",
    ],
    "Passing-Lane Obstruction": ["n_blocked_pass_lanes", "frac_blocked_pass_lanes"],
    "Compactness & Defensive Line": ["def_compactness_std", "def_line_depth_x", "presser_ahead_of_line"],
    "Local 10yd/15yd Superiority": ["local_def_10m", "local_att_10m", "local_num_adv_10m", "local_def_15m", "att_forward_space"],
    "Visibility & Global Counts": [
        "n_def_visible", "n_att_visible", "num_advantage",
        "n_open_attackers", "nearest_att_option_dist", "visible_area_sqm",
    ],
}

TOURNAMENTS = [
    ("UEFA Euro", "2020"),
    ("FIFA World Cup", "2022"),
    ("Women's World Cup", "2023"),
    ("UEFA Euro", "2024"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def safe_load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def clamp_pitch(x: float, y: float) -> tuple[float, float]:
    return (min(max(float(x), 0.0), PITCH_X), min(max(float(y), 0.0), PITCH_Y))


def pos_to_xt_bin(x: float, y: float) -> tuple[int, int]:
    cx, cy = clamp_pitch(x, y)
    return (min(int(cy / PITCH_Y * XT_NY), XT_NY - 1), min(int(cx / PITCH_X * XT_NX), XT_NX - 1))


def parse_ts_sec(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        p = ts.split(":")
        return int(p[0]) * 3600.0 + int(p[1]) * 60.0 + float(p[2])
    except (ValueError, IndexError):
        return 0.0


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    role_d = pd.DataFrame({f"role_{r}": (df["defender_role"] == r).astype(np.float32) for r in OUTFIELD_ROLES}, index=df.index)
    zone_d = pd.DataFrame({f"zone_{z}": (df["pitch_zone"] == z).astype(np.float32) for z in PITCH_ZONES}, index=df.index)
    base_df = pd.concat([df[BASE_NUMERIC_COLS].astype(np.float32), role_d, zone_d], axis=1)
    full_df = pd.concat([base_df, df[COVER_360_COLS].astype(np.float32)], axis=1)
    return base_df, full_df


def get_xgb_params() -> dict[str, Any]:
    return dict(
        n_estimators=1200, learning_rate=0.03, max_depth=5, min_child_weight=25,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=2.0,
        objective="reg:squarederror", eval_metric="rmse", early_stopping_rounds=50,
        tree_method="hist", random_state=SEED, n_jobs=-1,
    )


def train_two_head_xgb(X_tr, y_tr, a_tr, w_tr, X_va, y_va, a_va):
    p = get_xgb_params()
    mc, mh = xgb.XGBRegressor(**p), xgb.XGBRegressor(**p)
    mc.fit(X_tr.loc[a_tr == 1], y_tr[a_tr == 1], sample_weight=w_tr[a_tr == 1], eval_set=[(X_va.loc[a_va == 1], y_va[a_va == 1])], verbose=False)
    mh.fit(X_tr.loc[a_tr == 0], y_tr[a_tr == 0], sample_weight=w_tr[a_tr == 0], eval_set=[(X_va.loc[a_va == 0], y_va[a_va == 0])], verbose=False)
    return mc, mh


def eval_preds(y_true: np.ndarray, action: np.ndarray, pc: np.ndarray, ph: np.ndarray) -> dict[str, float]:
    yp = np.where(action == 1, pc, ph)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, yp))),
        "r2": float(r2_score(y_true, yp)),
        "pearson_r": float(pearsonr(y_true, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
    }


def fit_fold_propensity_ipw(X_tr, a_tr, X_va, a_va, X_all, a_all):
    clf = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.03, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    clf.fit(X_tr, a_tr, eval_set=[(X_va, a_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    p_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
    cal = LogisticRegression(C=1.0, random_state=SEED)
    cal.fit(np.log(p_va / (1 - p_va)).reshape(-1, 1), a_va)
    p_raw = np.clip(clf.predict_proba(X_all)[:, 1], 1e-6, 1 - 1e-6)
    p_cal = np.clip(cal.predict_proba(np.log(p_raw / (1 - p_raw)).reshape(-1, 1))[:, 1], 0.05, 0.95)
    p_bar = float(np.mean(a_tr))
    w = np.where(a_all == 1, p_bar / p_cal, (1.0 - p_bar) / (1.0 - p_cal))
    return np.clip(w, 0.2, 5.0).astype(np.float32)


def train_4outcome_fold(df_sub, X_full, tr_idx, va_idx, te_idx, y_all, epv_b_all, w_all):
    y_cls = np.zeros(len(df_sub), dtype=np.int64)
    y_cls[df_sub["y_progression"].to_numpy() == 1] = 1
    y_cls[df_sub["y_foul"].to_numpy() == 1] = 2
    y_cls[df_sub["y_shot"].to_numpy() == 1] = 3
    a_all = df_sub["action"].to_numpy(dtype=np.int64)

    X_te = X_full.iloc[te_idx]
    epv_b_te = epv_b_all[te_idx]
    out_te: dict[int, np.ndarray] = {}

    for act in (1, 0):
        tr_a = tr_idx[a_all[tr_idx] == act]
        va_a = va_idx[a_all[va_idx] == act]
        clf = xgb.XGBClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=5, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=2.0,
            objective="multi:softprob", num_class=4, eval_metric="mlogloss",
            early_stopping_rounds=50, tree_method="hist", random_state=SEED, n_jobs=-1,
        )
        clf.fit(X_full.iloc[tr_a], y_cls[tr_a], sample_weight=w_all[tr_a], eval_set=[(X_full.iloc[va_a], y_cls[va_a])], verbose=False)
        probs_te = clf.predict_proba(X_te)
        ev_te = probs_te[:, 0] * (-epv_b_te)

        reg_p = get_xgb_params()
        reg_p["min_child_weight"] = 15
        for k in (1, 2, 3):
            tr_k = tr_a[y_cls[tr_a] == k]
            va_k = va_a[y_cls[va_a] == k]
            if len(tr_k) >= 30 and len(va_k) >= 10:
                reg = xgb.XGBRegressor(**reg_p)
                reg.fit(X_full.iloc[tr_k], y_all[tr_k], sample_weight=w_all[tr_k], eval_set=[(X_full.iloc[va_k], y_all[va_k])], verbose=False)
                ev_te += probs_te[:, k] * reg.predict(X_te)
            else:
                ev_te += probs_te[:, k] * (float(y_all[tr_k].mean()) if len(tr_k) > 0 else 0.0)
        out_te[act] = ev_te.astype(np.float32)

    return out_te[1], out_te[0]


# ---------------------------------------------------------------------------
# Fast Single-Pass Raw Event Extraction for Zero-Leakage LOTO xT & Footage Audit
# ---------------------------------------------------------------------------
def extract_per_match_xt_and_event_info(df: pd.DataFrame) -> tuple[dict[int, tuple], dict[str, dict[str, Any]], dict[int, tuple[str, str]]]:
    """Single pass over raw match & event JSONs to collect:
      1. Per-match xT sufficient statistics (shot_cnt, shot_xg, move_cnt, trans_cnt)
      2. Exact 6s outcome coordinates/xG and event second for every engagement event_id
      3. Match home_team / away_team names for manual footage verification.
    """
    match_teams: dict[int, tuple[str, str]] = {}
    for mf in sorted(MATCHES_DIR.glob("*.json")):
        mlist = safe_load_json(mf)
        if not isinstance(mlist, list):
            continue
        for m in mlist:
            mid = m.get("match_id")
            if mid is not None:
                ht = (m.get("home_team") or {}).get("home_team_name", "Unknown")
                at = (m.get("away_team") or {}).get("away_team_name", "Unknown")
                match_teams[int(mid)] = (str(ht), str(at))

    eng_by_match = df.groupby("match_id")["event_id"].apply(set).to_dict()
    xt_stats_by_match: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    ev_info: dict[str, dict[str, Any]] = {}

    for mid in sorted(df["match_id"].unique()):
        events = safe_load_json(EVENTS_DIR / f"{mid}.json")
        if not isinstance(events, list):
            continue

        sc = np.zeros((XT_NY, XT_NX), dtype=np.float64)
        sxg = np.zeros((XT_NY, XT_NX), dtype=np.float64)
        mc = np.zeros((XT_NY, XT_NX), dtype=np.float64)
        tc = np.zeros((XT_NY, XT_NX, XT_NY, XT_NX), dtype=np.float64)

        ev_times = [parse_ts_sec(e.get("timestamp")) for e in events]
        target_ids = eng_by_match.get(mid, set())

        for idx, ev in enumerate(events):
            etype = (ev.get("type") or {}).get("name")
            loc = ev.get("location")

            # Accumulate xT counts
            if loc and len(loc) >= 2:
                sy, sx = pos_to_xt_bin(loc[0], loc[1])
                if etype == "Shot":
                    so = ev.get("shot") or {}
                    if (so.get("type") or {}).get("name") not in SET_PIECE_SHOT_TYPES:
                        sc[sy, sx] += 1.0
                        sxg[sy, sx] += float(so.get("statsbomb_xg") or 0.0)
                elif etype == "Pass":
                    po = ev.get("pass") or {}
                    if (po.get("type") or {}).get("name") not in SET_PIECE_PASS_TYPES:
                        mc[sy, sx] += 1.0
                        if po.get("outcome") is None:
                            el = po.get("end_location")
                            if el and len(el) >= 2:
                                ey, ex = pos_to_xt_bin(el[0], el[1])
                                tc[sy, sx, ey, ex] += 1.0
                elif etype == "Carry":
                    el = (ev.get("carry") or {}).get("end_location")
                    if el and len(el) >= 2:
                        mc[sy, sx] += 1.0
                        ey, ex = pos_to_xt_bin(el[0], el[1])
                        tc[sy, sx, ey, ex] += 1.0

            # If this is one of our 63,515 Pressure engagements, capture exact 6s outcome coordinate/xG & second
            ev_id = ev.get("id")
            if ev_id in target_ids:
                def_team = (ev.get("team") or {}).get("name", "Unknown")
                period = ev.get("period")
                t0 = ev_times[idx]
                sec_val = int(ev.get("second") or 0)

                # Check if presser committed a foul in the 2s/4-event window (for audit stratification)
                presser_id = (ev.get("player") or {}).get("id")
                presser_foul = False
                for j in range(idx + 1, min(len(events), idx + 5)):
                    ej = events[j]
                    if ej.get("period") != period or ev_times[j] - t0 > 2.0:
                        break
                    if (ej.get("team") or {}).get("name") == def_team and (ej.get("player") or {}).get("id") == presser_id:
                        if (ej.get("type") or {}).get("name") == "Foul Committed":
                            presser_foul = True

                # Exact 6s outcome coordinate / xG (matches src/2_build_dataset.py 1-to-1)
                last_att_loc = None
                outcome_kind = "no_change"
                outcome_loc = None
                shot_xg = 0.0

                j = idx + 1
                while j < len(events):
                    ej = events[j]
                    if ej.get("period") != period:
                        break
                    dt = ev_times[j] - t0
                    step = j - idx
                    if (step > 5 and dt > 6.0) or dt > 12.0:
                        break
                    tj = (ej.get("team") or {}).get("name")
                    etj = (ej.get("type") or {}).get("name")
                    if tj != def_team:
                        if etj == "Shot":
                            outcome_kind = "shot"
                            l = ej.get("location")
                            outcome_loc = (float(l[0]), float(l[1])) if (l and len(l) >= 2) else None
                            shot_xg = float((ej.get("shot") or {}).get("statsbomb_xg") or 0.0)
                            break
                        if etj == "Foul Won":
                            fw = ej.get("foul_won") or {}
                            if fw.get("penalty"):
                                outcome_kind = "penalty"
                                break
                            l = ej.get("location")
                            if l and len(l) >= 2:
                                outcome_kind = "foul"
                                outcome_loc = clamp_pitch(l[0], l[1])
                                break
                        if ej.get("out") is True or (etj == "Pass" and ((ej.get("pass") or {}).get("outcome") or {}).get("name") == "Out"):
                            outcome_kind = "turnover"
                            break
                        el = None
                        if etj == "Pass":
                            el = (ej.get("pass") or {}).get("end_location")
                        elif etj == "Carry":
                            el = (ej.get("carry") or {}).get("end_location")
                        if not el or len(el) < 2:
                            el = ej.get("location")
                        if el and len(el) >= 2:
                            last_att_loc = (float(el[0]), float(el[1]))
                    else:
                        if etj == "Foul Committed" and (ej.get("foul_committed") or {}).get("penalty"):
                            outcome_kind = "penalty"
                            break
                        if etj == "Ball Recovery" and not (ej.get("ball_recovery") or {}).get("recovery_failure"):
                            outcome_kind = "turnover"
                            break
                        if etj == "Interception":
                            io = ((ej.get("interception") or {}).get("outcome") or {}).get("name")
                            if io is None or io in WON_INTERCEPTION_OUTCOMES:
                                outcome_kind = "turnover"
                                break
                        if etj == "Duel" and ((ej.get("duel") or {}).get("type") or {}).get("name") == "Tackle":
                            if ((ej.get("duel") or {}).get("outcome") or {}).get("name") in WON_DUEL_OUTCOMES:
                                outcome_kind = "turnover"
                                break
                        if etj == "Clearance":
                            outcome_kind = "turnover"
                            break
                    j += 1

                if outcome_kind == "no_change" and last_att_loc is not None:
                    outcome_kind = "progression"
                    outcome_loc = last_att_loc

                ev_info[ev_id] = {
                    "second": sec_val,
                    "presser_foul": presser_foul,
                    "outcome_kind": outcome_kind,
                    "outcome_loc": outcome_loc,
                    "shot_xg": shot_xg,
                }

        xt_stats_by_match[int(mid)] = (sc, sxg, mc, tc)

    return xt_stats_by_match, ev_info, match_teams


def fit_xt_from_match_stats(xt_stats: dict[int, tuple], train_mids: list[int]) -> np.ndarray:
    sc = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    sxg = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    mc = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    tc = np.zeros((XT_NY, XT_NX, XT_NY, XT_NX), dtype=np.float64)
    for mid in train_mids:
        a, b, c, d = xt_stats[mid]
        sc += a
        sxg += b
        mc += c
        tc += d

    tot = sc + mc
    safe_tot = np.where(tot > 0, tot, 1.0)
    p_shot = sc / safe_tot
    p_move = mc / safe_tot
    g_val = np.where(sc > 0, sxg / np.where(sc > 0, sc, 1.0), 0.0)
    T = tc / np.where(mc > 0, mc, 1.0)[:, :, None, None]

    xt = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    for _ in range(50):
        xt_next = p_shot * g_val + p_move * np.tensordot(T, xt, axes=([2, 3], [0, 1]))
        if float(np.max(np.abs(xt_next - xt))) < 1e-5:
            xt = xt_next
            break
        xt = xt_next
    return xt


def recompute_epv_with_xt(df: pd.DataFrame, ev_info: dict[str, dict[str, Any]], xt_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    epv_b = np.zeros(n, dtype=np.float32)
    epv_a = np.zeros(n, dtype=np.float32)

    bxs = df["ball_x"].to_numpy()
    bys = df["ball_y"].to_numpy()
    eids = df["event_id"].to_numpy()

    for i in range(n):
        by, bx = pos_to_xt_bin(bxs[i], bys[i])
        eb = float(xt_grid[by, bx])
        epv_b[i] = eb

        info = ev_info[eids[i]]
        kind = info["outcome_kind"]
        if kind == "turnover":
            epv_a[i] = 0.0
        elif kind == "penalty":
            epv_a[i] = 0.76
        elif kind == "shot":
            loc = info["outcome_loc"]
            s_xt = float(xt_grid[pos_to_xt_bin(loc[0], loc[1])]) if loc is not None else 0.0
            epv_a[i] = max(s_xt, info["shot_xg"])
        elif kind == "foul":
            loc = info["outcome_loc"]
            f_xt = float(xt_grid[pos_to_xt_bin(loc[0], loc[1])]) if loc is not None else eb
            epv_a[i] = min(1.0, f_xt * 1.1)
        elif kind == "progression":
            loc = info["outcome_loc"]
            epv_a[i] = float(xt_grid[pos_to_xt_bin(loc[0], loc[1])]) if loc is not None else eb
        else:
            epv_a[i] = eb

    return epv_b, (epv_a - epv_b).astype(np.float32)


# ---------------------------------------------------------------------------
# Figure 6: 4-Tournament Zero-Leakage LOTO & Confounding Sensitivity
# ---------------------------------------------------------------------------
def plot_fig6_scientific_validation(loto_rows: list[dict[str, Any]], sens_data: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5,
        "axes.titleweight": "bold", "figure.facecolor": "white", "savefig.dpi": 300,
    })
    C_ORANGE, C_BLUE, C_TEAL, C_DARK, C_GRAY = "#D55E00", "#0072B2", "#009E73", "#1F2937", "#6B7280"

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4))

    # Left panel: 4-Tournament Zero-Leakage LOTO
    ax0 = axes[0]
    t_labels = [f"{r['tournament']}\n({r['n_matches']} matches, {r['n_rows']:,})" for r in loto_rows]
    r_noc = [r["xgb_nocover"]["pearson_r"] for r in loto_rows]
    r_ful = [r["xgb_full"]["pearson_r"] for r in loto_rows]
    r_4ot = [r["decomp_4out"]["pearson_r"] for r in loto_rows]

    x = np.arange(len(loto_rows))
    w = 0.26
    b1 = ax0.bar(x - w, r_noc, width=w, color=C_ORANGE, alpha=0.88, label="XGB No-Cover (Base)")
    b2 = ax0.bar(x, r_ful, width=w, color=C_BLUE, alpha=0.90, label="XGB Full (360 Cover)")
    b3 = ax0.bar(x + w, r_4ot, width=w, color=C_TEAL, alpha=0.94, label="4-Outcome Decomposed")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARK)

    ax0.set_xticks(x)
    ax0.set_xticklabels(t_labels, fontsize=8.8)
    ax0.set_ylabel("Unseen-Tournament Pearson r (Fold-Specific xT)", fontweight="bold")
    ax0.set_ylim(0, max(r_4ot) + 0.055)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=False, loc="upper right", fontsize=8.8)
    ax0.set_title("A. Zero-Leakage 4-Tournament LOTO Generalization\n(Fresh 3-Tournament xT Grid Refit Per Fold)", pad=10)

    # Right panel: Unobserved Confounding Sensitivity Curve
    ax1 = axes[1]
    deltas = np.asarray(sens_data["plot_deltas"], dtype=np.float64)
    vals_full_shift = np.asarray(sens_data["plot_policy_aipw_full_shift"], dtype=np.float64)
    vals_cf_shift = np.asarray(sens_data["plot_policy_aipw_cf_only"], dtype=np.float64)
    obs_val = float(sens_data["observed_defenders_aipw"])
    hold_val = float(sens_data["always_hold_aipw"])
    d_obs = float(sens_data["tipping_point_vs_observed"])
    d_hold = float(sens_data["tipping_point_vs_always_hold"])

    ax1.plot(deltas * 1000, vals_full_shift, color=C_TEAL, linewidth=2.6, marker="o", markersize=5, label="Our Val-P80 Policy (All Commits Shifted)")
    ax1.plot(deltas * 1000, vals_cf_shift, color=C_BLUE, linewidth=2.0, linestyle="--", marker="s", markersize=4, label="Our Val-P80 Policy (Counterfactual-Only Shift)")
    ax1.axhline(obs_val, color=C_ORANGE, linestyle=":", linewidth=1.8, label=f"Observed Defenders ({obs_val:+.5f})")
    ax1.axhline(hold_val, color=C_GRAY, linestyle="-.", linewidth=1.6, label=f"Always Hold ({hold_val:+.5f})")

    # Mark tipping points cleanly
    ax1.scatter([d_obs * 1000], [obs_val], color=C_ORANGE, s=110, zorder=6, edgecolor="white", linewidth=1.5)
    ax1.scatter([d_hold * 1000], [hold_val], color=C_DARK, s=110, zorder=6, edgecolor="white", linewidth=1.5)

    ax1.annotate(
        f"Tipping Point vs. Observed:\ndelta* = {d_obs:.5f} ({sens_data['tipping_pct_sd_vs_observed']:.1f}% of SD)",
        xy=(d_obs * 1000, obs_val),
        xytext=(d_obs * 1000 - 4.8, obs_val - 0.00085),
        fontsize=8.3, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#E69F00", linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4),
    )
    ax1.annotate(
        f"Tipping Point vs. Always Hold:\ndelta* = {d_hold:.5f} ({sens_data['tipping_pct_sd_vs_hold']:.1f}% of SD)",
        xy=(d_hold * 1000, hold_val),
        xytext=(d_hold * 1000 - 5.2, hold_val + 0.00038),
        fontsize=8.3, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E0F2FE", edgecolor=C_BLUE, linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.4),
    )

    ax1.set_xlabel("Hidden Confounding Bias Against Commit: delta_confound (x 10^-3 EPV)", fontweight="bold")
    ax1.set_ylabel("Test AIPW Expected delta_epv Allowed (Lower = Better)", fontweight="bold")
    ax1.set_xlim(-0.3, 10.4)
    ax1.set_ylim(0.0014, 0.00455)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.3)
    ax1.set_title("B. Exploratory AIPW Confounding Sensitivity (Tipping-Point Test)\nVal-P80 Sensitivity Under Added Commit Bias [0, 0.010]", pad=10)

    fig.suptitle("Session 7 Final Scientific Validation: Out-of-Tournament Generalization & Causal Robustness", fontsize=13.8, fontweight="bold", color=C_DARK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig6_scientific_validation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    df = pd.read_parquet(PROCESSED_DIR / "engagements.parquet")
    test_pred = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    metrics_s6 = safe_load_json(RESULTS_DIR / "metrics.json")

    print("Extracting per-match xT sufficient stats and exact 6s outcome coordinates from raw JSONs...")
    xt_stats_by_match, ev_info, match_teams = extract_per_match_xt_and_event_info(df)
    print(f"Extracted stats for {len(xt_stats_by_match)} matches & {len(ev_info):,} engagements in {time.time()-t0:.1f}s.")

    # =========================================================================
    # 1. ZERO-LEAKAGE 4-TOURNAMENT LOTO HOLDOUT
    # =========================================================================
    print("\n" + "=" * 92)
    print("1. ZERO-LEAKAGE 4-TOURNAMENT LOTO (FRESH 3-TOURNAMENT xT GRID REFIT PER FOLD)")
    print("=" * 92)
    loto_rows: list[dict[str, Any]] = []
    a_all = df["action"].to_numpy(dtype=np.int64)

    for comp, seas in TOURNAMENTS:
        te_mask = ((df["competition"] == comp) & (df["season"] == seas)).to_numpy()
        trval_idx = np.nonzero(~te_mask)[0]
        te_idx = np.nonzero(te_mask)[0]

        train_mids = sorted(df.iloc[trval_idx]["match_id"].unique().tolist())
        test_mids = sorted(df.iloc[te_idx]["match_id"].unique().tolist())
        assert len(set(train_mids) & set(test_mids)) == 0

        # Refit fresh 16x12 xT grid strictly on the 3 training tournaments
        xt_fold = fit_xt_from_match_stats(xt_stats_by_match, train_mids)
        epv_b_fold, y_fold = recompute_epv_with_xt(df, ev_info, xt_fold)

        df_fold = df.copy()
        df_fold["epv_before"] = epv_b_fold
        X_base_f, X_full_f = build_features(df_fold)

        # Inner 85/15 match-grouped split on the 3 training tournaments for early stopping
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
        itr_rel, iva_rel = next(gss.split(trval_idx, y_fold[trval_idx], df.iloc[trval_idx]["match_id"].to_numpy()))
        tr_idx = trval_idx[itr_rel]
        va_idx = trval_idx[iva_rel]

        # Refit propensity IPW strictly on the 3 training tournaments
        w_fold = fit_fold_propensity_ipw(
            X_full_f.iloc[tr_idx], a_all[tr_idx],
            X_full_f.iloc[va_idx], a_all[va_idx],
            X_full_f, a_all,
        )

        # XGB No-Cover
        mc_b, mh_b = train_two_head_xgb(X_base_f.iloc[tr_idx], y_fold[tr_idx], a_all[tr_idx], w_fold[tr_idx], X_base_f.iloc[va_idx], y_fold[va_idx], a_all[va_idx])
        m_noc = eval_preds(y_fold[te_idx], a_all[te_idx], mc_b.predict(X_base_f.iloc[te_idx]), mh_b.predict(X_base_f.iloc[te_idx]))

        # XGB Full
        mc_f, mh_f = train_two_head_xgb(X_full_f.iloc[tr_idx], y_fold[tr_idx], a_all[tr_idx], w_fold[tr_idx], X_full_f.iloc[va_idx], y_fold[va_idx], a_all[va_idx])
        m_ful = eval_preds(y_fold[te_idx], a_all[te_idx], mc_f.predict(X_full_f.iloc[te_idx]), mh_f.predict(X_full_f.iloc[te_idx]))

        # Model H2 (4-Outcome Decomposed)
        p4_c, p4_h = train_4outcome_fold(df_fold, X_full_f, tr_idx, va_idx, te_idx, y_fold, epv_b_fold, w_fold)
        m_4out = eval_preds(y_fold[te_idx], a_all[te_idx], p4_c, p4_h)

        rel_lift_full = (m_ful["pearson_r"] / max(m_noc["pearson_r"], 1e-6) - 1.0) * 100.0
        rel_lift_4out = (m_4out["pearson_r"] / max(m_noc["pearson_r"], 1e-6) - 1.0) * 100.0

        row = {
            "tournament": f"{comp} {seas}",
            "n_matches": len(test_mids),
            "n_rows": int(len(te_idx)),
            "fold_xt_max": float(np.max(xt_fold)),
            "xgb_nocover": m_noc,
            "xgb_full": m_ful,
            "decomp_4out": m_4out,
            "rel_r_lift_full_pct": float(rel_lift_full),
            "rel_r_lift_4out_pct": float(rel_lift_4out),
        }
        loto_rows.append(row)

    print(f"  {'Held-Out Tournament':<24} {'Matches':>7} {'Rows':>7} | {'No-Cover RMSE / r':>18} | {'XGB Full RMSE / r':>18} | {'4-Outcome RMSE / r':>18} | {'4-Out r Lift':>12}")
    print(f"  {'-'*24} {'-'*7} {'-'*7}-+-{'-'*18}-+-{'-'*18}-+-{'-'*18}-+-{'-'*12}")
    for r in loto_rows:
        print(
            f"  {r['tournament']:<24} {r['n_matches']:>7} {r['n_rows']:>7,} | "
            f"{r['xgb_nocover']['rmse']:.5f} / {r['xgb_nocover']['pearson_r']:.4f} | "
            f"{r['xgb_full']['rmse']:.5f} / {r['xgb_full']['pearson_r']:.4f} | "
            f"{r['decomp_4out']['rmse']:.5f} / {r['decomp_4out']['pearson_r']:.4f} | "
            f"{r['rel_r_lift_4out_pct']:>+11.1f}%"
        )

    # =========================================================================
    # 2. FEATURE IMPORTANCE (GAIN + PERMUTATION) & LOGO 7-GROUP ABLATION
    # =========================================================================
    print("\n" + "=" * 92)
    print("2. FEATURE IMPORTANCE (GAIN & PERMUTATION) & LEAVE-ONE-GROUP-OUT (LOGO) ABLATION")
    print("=" * 92)
    X_base, X_full = build_features(df)
    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()
    y_all = df["delta_epv_6s"].to_numpy(dtype=np.float32)

    w_std = fit_fold_propensity_ipw(
        X_full.loc[tr_mask], a_all[tr_mask],
        X_full.loc[va_mask], a_all[va_mask],
        X_full, a_all,
    )
    mc_full, mh_full = train_two_head_xgb(
        X_full.loc[tr_mask], y_all[tr_mask], a_all[tr_mask], w_std[tr_mask],
        X_full.loc[va_mask], y_all[va_mask], a_all[va_mask],
    )
    X_te = X_full.loc[te_mask].copy()
    y_te = y_all[te_mask]
    a_te = a_all[te_mask]
    base_full_eval = eval_preds(y_te, a_te, mc_full.predict(X_te), mh_full.predict(X_te))

    # XGBoost Gain Importance (average normalized gain across Commit & Hold heads)
    g_c = mc_full.get_booster().get_score(importance_type="gain")
    g_h = mh_full.get_booster().get_score(importance_type="gain")
    sum_gc = sum(g_c.values()) or 1.0
    sum_gh = sum(g_h.values()) or 1.0
    gain_scores = {col: 0.5 * (g_c.get(col, 0.0) / sum_gc + g_h.get(col, 0.0) / sum_gh) for col in X_full.columns}
    top15_gain = sorted(gain_scores.items(), key=lambda kv: kv[1], reverse=True)[:15]

    # Test-set Permutation Importance (n_repeats=5, RMSE increase)
    rng = np.random.default_rng(SEED)
    perm_scores: dict[str, float] = {}
    base_rmse = base_full_eval["rmse"]
    for col in X_full.columns:
        orig_vals = X_te[col].to_numpy().copy()
        deltas = []
        for _ in range(5):
            X_te[col] = rng.permutation(orig_vals)
            yp = np.where(a_te == 1, mc_full.predict(X_te), mh_full.predict(X_te))
            deltas.append(float(np.sqrt(mean_squared_error(y_te, yp))) - base_rmse)
        X_te[col] = orig_vals
        perm_scores[col] = float(np.mean(deltas))
    top15_perm = sorted(perm_scores.items(), key=lambda kv: kv[1], reverse=True)[:15]

    print("\n  Top 15 Features by XGBoost Normalized Gain | Top 15 by Test Permutation Importance (dRMSE):")
    print(f"  {'Rank':<4} {'Gain Feature':<28} {'NormGain':>9}  |  {'Perm Feature':<28} {'Perm dRMSE':>11}")
    print(f"  {'-'*4} {'-'*28} {'-'*9}--+--{'-'*28} {'-'*11}")
    for rk in range(15):
        gf, gv = top15_gain[rk]
        pf, pv = top15_perm[rk]
        print(f"  {rk+1:<4} {gf:<28} {gv:>9.4f}  |  {pf:<28} {pv:>+11.6f}")

    # Leave-One-Group-Out (LOGO) Ablation
    logo_results: list[dict[str, Any]] = []
    print(f"\n  Leave-One-Group-Out (LOGO) Ablation (Full 52-col baseline: RMSE={base_full_eval['rmse']:.5f}, r={base_full_eval['pearson_r']:.4f}):")
    print(f"  {'Dropped Feature Group':<30} {'Cols':>4} {'Test RMSE':>10} {'RMSE Drop':>11} {'Test r':>8} {'r Drop':>9}")
    print(f"  {'-'*30} {'-'*4} {'-'*10} {'-'*11} {'-'*8} {'-'*9}")
    for gname, gcols in LOGO_GROUPS.items():
        keep_cols = [c for c in X_full.columns if c not in gcols]
        mc_g, mh_g = train_two_head_xgb(
            X_full.loc[tr_mask, keep_cols], y_all[tr_mask], a_all[tr_mask], w_std[tr_mask],
            X_full.loc[va_mask, keep_cols], y_all[va_mask], a_all[va_mask],
        )
        ev_g = eval_preds(y_te, a_te, mc_g.predict(X_full.loc[te_mask, keep_cols]), mh_g.predict(X_full.loc[te_mask, keep_cols]))
        rmse_drop = ev_g["rmse"] - base_full_eval["rmse"]  # positive = removing group hurt RMSE
        r_drop = base_full_eval["pearson_r"] - ev_g["pearson_r"]  # positive = removing group hurt r
        logo_results.append({
            "group": gname, "n_cols": len(gcols),
            "rmse": ev_g["rmse"], "rmse_degradation": float(rmse_drop),
            "pearson_r": ev_g["pearson_r"], "r_degradation": float(r_drop),
        })
        print(f"  {gname:<30} {len(gcols):>4} {ev_g['rmse']:>10.5f} {rmse_drop:>+11.6f} {ev_g['pearson_r']:>8.4f} {r_drop:>+9.4f}")

    # =========================================================================
    # 3. DDQ RANKING STABILITY ACROSS 5 MODEL ARCHITECTURES
    # =========================================================================
    print("\n" + "=" * 92)
    print("3. DDQ RANKING STABILITY ACROSS 5 MODEL ARCHITECTURES (Test Defenders n >= 15)")
    print("=" * 92)
    def_te = test_pred[test_pred["defender_role"].isin(DEFENDER_ROLES)].copy()
    est_advs = {
        "4-Outcome Decomp": def_te["decomp_4out_ev_hold"].to_numpy() - def_te["decomp_4out_ev_commit"].to_numpy(),
        "Val-Weighted Ens": def_te["ev_hold"].to_numpy() - def_te["ev_commit"].to_numpy(),
        "XGB Full": def_te["xgb_ev_hold"].to_numpy() - def_te["xgb_ev_commit"].to_numpy(),
        "Hybrid GAT+XGB": def_te["hybrid_ev_hold"].to_numpy() - def_te["hybrid_ev_commit"].to_numpy(),
        "R-Learner": def_te["tau_r"].to_numpy(),
    }

    # Compute EB-shrunk DDQ per player (min >= 15 engagements in test) for each estimator
    est_names = list(est_advs.keys())
    player_counts = def_te.groupby("player_id").size()
    elig_pids = sorted(player_counts[player_counts >= 15].index.tolist())
    def_elig = def_te[def_te["player_id"].isin(elig_pids)].copy()
    act_elig = def_elig["action"].to_numpy()

    eb_by_est: dict[str, pd.Series] = {}
    for ename, adv_all in est_advs.items():
        # Match same eligibility mask and calibrate P80 on full test_pred for clean comparison
        full_adv_map = {
            "4-Outcome Decomp": test_pred["decomp_4out_ev_hold"] - test_pred["decomp_4out_ev_commit"],
            "Val-Weighted Ens": test_pred["ev_hold"] - test_pred["ev_commit"],
            "XGB Full": test_pred["xgb_ev_hold"] - test_pred["xgb_ev_commit"],
            "Hybrid GAT+XGB": test_pred["hybrid_ev_hold"] - test_pred["hybrid_ev_commit"],
            "R-Learner": test_pred["tau_r"],
        }[ename].to_numpy()
        tau_p80 = float(np.percentile(full_adv_map, 80))
        sub_adv = adv_all[def_te["player_id"].isin(elig_pids).to_numpy()] - tau_p80
        ddq_row = np.where(act_elig == 1, sub_adv, -sub_adv)

        tmp = pd.DataFrame({"player_id": def_elig["player_id"].to_numpy(), "ddq": ddq_row})
        g = tmp.groupby("player_id")["ddq"].agg(["count", "mean", "std"]).reindex(elig_pids)
        se2 = (g["std"].fillna(0.0) ** 2) / g["count"]
        mu0 = float(np.average(g["mean"], weights=g["count"]))
        tau2 = max(float(np.var(g["mean"])) - float(np.mean(se2)), 1e-8)
        w_eb = tau2 / (tau2 + se2)
        eb_by_est[ename] = w_eb * g["mean"] + (1.0 - w_eb) * mu0

    spearman_mat = np.zeros((5, 5), dtype=np.float64)
    kendall_mat = np.zeros((5, 5), dtype=np.float64)
    for i, n1 in enumerate(est_names):
        for j, n2 in enumerate(est_names):
            spearman_mat[i, j] = float(spearmanr(eb_by_est[n1], eb_by_est[n2])[0])
            kendall_mat[i, j] = float(kendalltau(eb_by_est[n1], eb_by_est[n2])[0])

    print(f"  Eligible test defenders (CB/FB/WB/CDM, n >= 15): {len(elig_pids)}")
    print("\n  5x5 Spearman Rank Correlation (rho):")
    hdr = "  " + f"{'Estimator':<18}" + "".join(f"{n[:14]:>15}" for n in est_names)
    print(hdr)
    for i, n1 in enumerate(est_names):
        print("  " + f"{n1:<18}" + "".join(f"{spearman_mat[i, j]:>15.4f}" for j in range(5)))

    print("\n  5x5 Kendall's Tau:")
    print(hdr)
    for i, n1 in enumerate(est_names):
        print("  " + f"{n1:<18}" + "".join(f"{kendall_mat[i, j]:>15.4f}" for j in range(5)))

    off_diag_rho = [spearman_mat[i, j] for i in range(5) for j in range(i + 1, 5)]
    off_diag_tau = [kendall_mat[i, j] for i in range(5) for j in range(i + 1, 5)]
    print(f"  Mean pairwise Spearman rho = {np.mean(off_diag_rho):.4f} | Mean pairwise Kendall tau = {np.mean(off_diag_tau):.4f}")

    # =========================================================================
    # 4. UNOBSERVED CONFOUNDING SENSITIVITY ANALYSIS (TIPPING-POINT STRESS TEST)
    # =========================================================================
    print("\n" + "=" * 92)
    print("4. UNOBSERVED CONFOUNDING SENSITIVITY ANALYSIS (TIPPING-POINT STRESS TEST)")
    print("=" * 92)
    pi_p80 = test_pred["optimal_action"].to_numpy(dtype=np.int64)
    a_tp = test_pred["action"].to_numpy(dtype=np.int64)
    y_tp = test_pred["delta_epv_6s"].to_numpy(dtype=np.float64)
    sd_y = float(np.std(y_tp))

    op = metrics_s6["offpolicy_aipw_test"]
    base_policy_aipw = float(op["Our Policy (Val-P80 Calibrated)"]["mean"])
    obs_def_aipw = float(op["Observed Defender Policy"]["mean"])
    always_hold_aipw = float(op["Always Hold"]["mean"])

    p_commit_pi = float(np.mean(pi_p80 == 1))
    p_cf_commit = float(np.mean((pi_p80 == 1) & (a_tp == 0)))

    # Analytical tipping points (conservative full-commit shift: base + delta * P(pi=1))
    tip_obs = (obs_def_aipw - base_policy_aipw) / p_commit_pi
    tip_hold = (always_hold_aipw - base_policy_aipw) / p_commit_pi
    tip_obs_cf = (obs_def_aipw - base_policy_aipw) / p_cf_commit
    tip_hold_cf = (always_hold_aipw - base_policy_aipw) / p_cf_commit

    grid_deltas = [round(0.0005 * k, 4) for k in range(11)]  # 0.0000 .. 0.0050
    plot_deltas = [round(0.001 * k, 4) for k in range(11)]   # 0.0000 .. 0.0100
    sens_table = []
    print(f"  Test delta_epv_6s SD = {sd_y:.5f} | Policy P(pi=1) = {p_commit_pi*100:.2f}% | Counterfactual P(pi=1, A=0) = {p_cf_commit*100:.2f}%")
    print(f"  {'delta_confound':>15} {'% of SD':>9} {'Policy AIPW (Full Shift)':>25} {'Policy AIPW (CF-Only)':>23} {'Beats Obs?':>11} {'Beats Hold?':>12}")
    for d in grid_deltas:
        v_full = base_policy_aipw + d * p_commit_pi
        v_cf = base_policy_aipw + d * p_cf_commit
        sens_table.append({
            "delta_confound": d,
            "pct_of_sd": float(d / sd_y * 100.0),
            "policy_aipw_full_shift": float(v_full),
            "policy_aipw_cf_only": float(v_cf),
            "beats_observed": bool(v_full < obs_def_aipw),
            "beats_always_hold": bool(v_full < always_hold_aipw),
        })
        print(f"  {d:>15.4f} {d/sd_y*100:>8.2f}% {v_full:>25.5f} {v_cf:>23.5f} {str(v_full < obs_def_aipw):>11} {str(v_full < always_hold_aipw):>12}")

    print(f"\n  Tipping Point vs. Observed Defenders (+0.00301):")
    print(f"    Conservative (all commits shifted)  : delta* = {tip_obs:.5f} ({tip_obs/sd_y*100:.2f}% of delta_epv SD)")
    print(f"    Counterfactual-only (pi=1 & A=0)    : delta* = {tip_obs_cf:.5f} ({tip_obs_cf/sd_y*100:.2f}% of delta_epv SD)")
    print(f"  Tipping Point vs. Always Hold (+0.00366):")
    print(f"    Conservative (all commits shifted)  : delta* = {tip_hold:.5f} ({tip_hold/sd_y*100:.2f}% of delta_epv SD)")
    print(f"    Counterfactual-only (pi=1 & A=0)    : delta* = {tip_hold_cf:.5f} ({tip_hold_cf/sd_y*100:.2f}% of delta_epv SD)")

    sens_data = {
        "delta_epv_6s_test_sd": sd_y,
        "observed_defenders_aipw": obs_def_aipw,
        "always_hold_aipw": always_hold_aipw,
        "base_policy_aipw": base_policy_aipw,
        "policy_commit_rate": p_commit_pi,
        "counterfactual_commit_rate": p_cf_commit,
        "tipping_point_vs_observed": float(tip_obs),
        "tipping_pct_sd_vs_observed": float(tip_obs / sd_y * 100.0),
        "tipping_point_vs_always_hold": float(tip_hold),
        "tipping_pct_sd_vs_hold": float(tip_hold / sd_y * 100.0),
        "tipping_point_cf_only_vs_observed": float(tip_obs_cf),
        "tipping_point_cf_only_vs_hold": float(tip_hold_cf),
        "grid_0_to_005": sens_table,
        "plot_deltas": plot_deltas,
        "plot_policy_aipw_full_shift": [float(base_policy_aipw + d * p_commit_pi) for d in plot_deltas],
        "plot_policy_aipw_cf_only": [float(base_policy_aipw + d * p_cf_commit) for d in plot_deltas],
    }

    # =========================================================================
    # 5. EXPORT STRATIFIED 30-CLIP MANUAL FOOTAGE VERIFICATION SAMPLE
    # =========================================================================
    print("\n" + "=" * 92)
    print("5. EXPORTING STRATIFIED 30-CLIP MANUAL FOOTAGE VERIFICATION SAMPLE")
    print("=" * 92)
    df_audit = df.copy()
    df_audit["second"] = [ev_info[eid]["second"] for eid in df_audit["event_id"]]
    df_audit["presser_foul"] = [ev_info[eid]["presser_foul"] for eid in df_audit["event_id"]]
    df_audit["home_team"] = [match_teams.get(int(m), ("Unknown", "Unknown"))[0] for m in df_audit["match_id"]]
    df_audit["away_team"] = [match_teams.get(int(m), ("Unknown", "Unknown"))[1] for m in df_audit["match_id"]]

    strata_defs = [
        ("Commit_Won_Tackle", (df_audit["action"] == 1) & (df_audit["commit_won"] == 1)),
        ("Commit_Lost_or_DribbledPast", (df_audit["action"] == 1) & (df_audit["commit_won"] == 0) & (~df_audit["presser_foul"])),
        ("Commit_Foul", (df_audit["action"] == 1) & (df_audit["presser_foul"])),
        ("Hold_Turnover", (df_audit["action"] == 0) & (df_audit["outcome_reason"] == "turnover")),
        ("Hold_Progression", (df_audit["action"] == 0) & (df_audit["outcome_reason"] == "progression")),
        ("Hold_Shot", (df_audit["action"] == 0) & (df_audit["outcome_reason"] == "shot")),
    ]
    sampled_parts = []
    for s_name, mask in strata_defs:
        sub = df_audit.loc[mask].sample(n=5, random_state=SEED).copy()
        sub["stratum"] = s_name
        sampled_parts.append(sub)

    audit_sample = pd.concat(sampled_parts, ignore_index=True)
    audit_sample["manual_verified_label"] = ""
    audit_cols = [
        "stratum", "competition", "season", "match_id", "home_team", "away_team",
        "period", "minute", "second", "player_name", "defender_role",
        "action", "commit_won", "outcome_reason", "n_cover_goal_side",
        "delta_epv_6s", "manual_verified_label",
    ]
    audit_out = RESULTS_DIR / "manual_label_audit_sample.csv"
    audit_sample[audit_cols].to_csv(audit_out, index=False)
    print(f"  Saved {audit_out} ({len(audit_sample)} stratified clips: 5 per stratum x 6 strata)")

    # =========================================================================
    # 6. SAVE METRICS JSON & GENERATE FIGURE 6
    # =========================================================================
    out_json = {
        "seed": SEED,
        "loto_4_tournaments_zero_leakage": loto_rows,
        "feature_importance": {
            "top15_xgb_gain": [{"feature": f, "norm_gain": float(v)} for f, v in top15_gain],
            "top15_test_permutation_rmse": [{"feature": f, "perm_drmse": float(v)} for f, v in top15_perm],
        },
        "logo_feature_group_ablation": {
            "full_52col_baseline": base_full_eval,
            "groups": logo_results,
        },
        "ddq_stability_5x5": {
            "n_eligible_test_defenders_ge15": len(elig_pids),
            "estimators": est_names,
            "spearman_rho_matrix": spearman_mat.tolist(),
            "kendall_tau_matrix": kendall_mat.tolist(),
            "mean_pairwise_spearman_rho": float(np.mean(off_diag_rho)),
            "mean_pairwise_kendall_tau": float(np.mean(off_diag_tau)),
        },
        "confounding_sensitivity": sens_data,
        "manual_audit_sample_rows": int(len(audit_sample)),
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "final_validation_metrics.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig6_scientific_validation(loto_rows, sens_data)

    p6 = FIG_DIR / "fig6_scientific_validation.png"
    img6 = plt.imread(p6)
    print(f"\nVerified {p6} | {p6.stat().st_size/1024:.1f} KB | shape={img6.shape[1]}x{img6.shape[0]} px")
    print(f"Saved results/final_validation_metrics.json | Total runtime: {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
