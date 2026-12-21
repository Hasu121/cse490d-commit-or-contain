"""Session 6 (v2 Final): Publication-Ready 300-DPI Figures for Commit-or-Contain.

Reads strictly from:
  - data/processed/test_predictions.parquet
  - data/raw/statsbomb_360/three-sixty/<match_id>.json (only for the 2 Fig 1 examples)
  - results/metrics.json
  - results/player_ddq.csv

Generates 5 publication-grade 300-DPI figures in results/figures/:
  1. fig1_freeze_frame_decisions.png
  2. fig2_tactical_decision_boundaries.png
  3. fig3_model_benchmark_ablation.png
  4. fig4_defender_ddq_leaderboard.png
  5. fig5_causal_validation_and_generalization.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

# ---------------------------------------------------------------------------
# Paths & Styling
# ---------------------------------------------------------------------------
PROCESSED_DIR = Path("data/processed")
RAW_TS_DIR = Path("data/raw/statsbomb_360/three-sixty")
RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

PITCH_X = 120.0
PITCH_Y = 80.0

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    }
)


def safe_load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARNING] Could not read {path}: {exc}")
        return None


def flip_xy(x: float, y: float) -> tuple[float, float]:
    return (PITCH_X - float(x), PITCH_Y - float(y))


def load_single_freeze_frame(match_id: int, event_id: str) -> dict[str, Any] | None:
    ts_list = safe_load_json(RAW_TS_DIR / f"{match_id}.json")
    if not isinstance(ts_list, list):
        return None
    for frame in ts_list:
        if isinstance(frame, dict) and frame.get("event_uuid") == event_id:
            return frame
    return None


# ---------------------------------------------------------------------------
# Figure 1: Side-by-Side 360 Freeze-Frame Decision Plots
# ---------------------------------------------------------------------------
def plot_fig1_freeze_frames(test_df: pd.DataFrame) -> None:
    commit_ev_id = "8c43f6b9-d740-4a74-ad48-139f40c65d8f"
    hold_ev_id = "06b208f7-7491-4737-9b83-5d3f68471f0c"

    c_rows = test_df[test_df["event_id"] == commit_ev_id]
    h_rows = test_df[test_df["event_id"] == hold_ev_id]

    if len(c_rows) == 0 or float(c_rows.iloc[0]["calibrated_adv"]) <= 0:
        p95 = test_df["calibrated_adv"].quantile(0.95)
        c_rows = test_df[
            (test_df["calibrated_adv"] >= p95)
            & (test_df["n_cover_goal_side"] >= 2)
            & (test_df["defender_role"].isin(["CB", "FB/WB", "CDM"]))
            & (test_df["action"] == 1)
        ].sort_values("calibrated_adv", ascending=False)
    if len(h_rows) == 0 or float(h_rows.iloc[0]["calibrated_adv"]) >= 0:
        h_rows = test_df[
            (test_df["n_cover_goal_side"] == 0)
            & (test_df["defender_role"].isin(["CB", "FB/WB"]))
        ].sort_values("calibrated_adv", ascending=True)

    examples = [
        (c_rows.iloc[0], "RECOMMENDED: COMMIT / TACKLE", C_TEAL),
        (h_rows.iloc[0], "RECOMMENDED: HOLD / CONTAIN", C_ORANGE),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#F4F7F5", line_color="#9CA3AF", linewidth=1.1, goal_type="box")

    for ax, (row, rec_banner, accent) in zip(axes, examples):
        pitch.draw(ax=ax)
        frame = load_single_freeze_frame(int(row["match_id"]), str(row["event_id"]))
        presser_x, presser_y = float(row["presser_x"]), float(row["presser_y"])
        ball_x, ball_y = float(row["ball_x"]), float(row["ball_y"])

        if frame is not None:
            va = frame.get("visible_area") or []
            if len(va) >= 6:
                n_pts = len(va) // 2
                poly_pts = [flip_xy(va[2 * k], va[2 * k + 1]) for k in range(n_pts)]
                ax.add_patch(mpatches.Polygon(poly_pts, closed=True, facecolor="#DBEAFE", edgecolor="#93C5FD", alpha=0.35, linewidth=1.0, zorder=1))

            cover_pts: list[tuple[float, float]] = []
            for p in frame.get("freeze_frame", []):
                ploc = p.get("location")
                if not ploc or len(ploc) < 2 or p.get("actor"):
                    continue
                px, py = flip_xy(ploc[0], ploc[1])
                if p.get("teammate"):
                    if (px > presser_x) and (math.hypot(px - presser_x, py - presser_y) <= 25.0):
                        cover_pts.append((px, py))
                        ax.scatter(px, py, s=135, facecolor=C_TEAL, edgecolor="white", linewidth=1.6, zorder=5)
                    else:
                        ax.scatter(px, py, s=90, facecolor=C_BLUE, edgecolor="white", linewidth=1.2, alpha=0.85, zorder=4)
                else:
                    ax.scatter(px, py, s=90, facecolor=C_ORANGE, edgecolor="white", linewidth=1.2, alpha=0.85, zorder=4)

            for cx, cy in cover_pts:
                ax.plot([presser_x, cx], [presser_y, cy], linestyle="--", color=C_TEAL, linewidth=2.0, alpha=0.9, zorder=3)
                ax.plot([cx, 120.0], [cy, 40.0], linestyle=":", color=C_TEAL, linewidth=1.0, alpha=0.45, zorder=2)

        ax.plot([ball_x, presser_x], [ball_y, presser_y], color=C_DARK, linewidth=1.6, zorder=4)
        ax.scatter(ball_x, ball_y, s=210, marker="*", facecolor=C_YELLOW, edgecolor=C_DARK, linewidth=1.2, zorder=7)
        ax.scatter(presser_x, presser_y, s=180, facecolor=C_BLUE, edgecolor=C_DARK, linewidth=2.2, zorder=6)

        ax.annotate("", xy=(34, 6), xytext=(10, 6), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.6), zorder=8)
        ax.text(22, 10.2, "Attack Direction (Defended Goal ->)", ha="center", va="bottom", fontsize=8.5, color=C_DARK, fontweight="bold")

        actual_lbl = "Commit" if int(row["action"]) == 1 else "Hold"
        outcome_lbl = str(row["outcome_reason"]).replace("_", " ").title()
        callout = (
            f"{rec_banner}\n"
            f"EV(Commit): {row['ev_commit']:+.4f}  |  EV(Hold): {row['ev_hold']:+.4f}\n"
            f"Calibrated Adv: {row['calibrated_adv']:+.4f}  (tau = {row['tau_val_p80']:.4f})\n"
            f"Goal-Side Cover: {int(row['n_cover_goal_side'])}  |  GAT Cover Attn: {row['gat_mean_cover_attn']:.4f}\n"
            f"Actual: {actual_lbl} -> {outcome_lbl} (delta_epv = {row['delta_epv_6s']:+.4f})"
        )
        ax.text(
            4.5, 75.5, callout, fontsize=8.6, va="bottom", ha="left", color=C_DARK, family="monospace",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor=accent, linewidth=2.0, alpha=0.95), zorder=9,
        )
        ax.set_title(f"{row['player_name']} ({row['team_name']}, {row['defender_role']}) — {row['competition']} {row['season']} ({int(row['minute'])}')", fontsize=11.2, fontweight="bold", color=C_DARK, pad=10)

    legend_handles = [
        plt.Line2D([0], [0], marker="*", color="w", label="Ball Carrier", markerfacecolor=C_YELLOW, markeredgecolor=C_DARK, markersize=13),
        plt.Line2D([0], [0], marker="o", color="w", label="Pressing Defender", markerfacecolor=C_BLUE, markeredgecolor=C_DARK, markeredgewidth=1.8, markersize=10),
        plt.Line2D([0], [0], marker="o", color="w", label="Goal-Side Cover (<=25 yd)", markerfacecolor=C_TEAL, markeredgecolor="white", markersize=10),
        plt.Line2D([0], [0], marker="o", color="w", label="Other Defender", markerfacecolor=C_BLUE, markeredgecolor="white", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Attacking Option", markerfacecolor=C_ORANGE, markeredgecolor="white", markersize=8),
        mpatches.Patch(facecolor="#DBEAFE", edgecolor="#93C5FD", alpha=0.5, label="360 Visible Area"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=9.2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Counterfactual 360 Freeze-Frame Decisions (v2): How Goal-Side Cover Flips Commit vs. Contain", fontsize=14, fontweight="bold", color=C_DARK, y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = FIG_DIR / "fig1_freeze_frame_decisions.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: Tactical Decision Boundaries
# ---------------------------------------------------------------------------
def plot_fig2_tactical_boundaries(test_df: pd.DataFrame, metrics: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.5, 6.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

    ax_pitch = fig.add_subplot(gs[0, 0])
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#F8FAFC", line_color="#374151", linewidth=1.1)
    pitch.draw(ax=ax_pitch)

    def_df = test_df[test_df["defender_role"].isin(["CB", "FB/WB"])].copy()
    bin_stat = pitch.bin_statistic(def_df["ball_x"], def_df["ball_y"], values=def_df["optimal_action"] * 100.0, statistic="mean", bins=(6, 4))
    cnt_stat = pitch.bin_statistic(def_df["ball_x"], def_df["ball_y"], statistic="count", bins=(6, 4))
    masked = np.where(cnt_stat["statistic"] >= 10, bin_stat["statistic"], np.nan)
    bin_stat["statistic"] = masked

    pcm = pitch.heatmap(bin_stat, ax=ax_pitch, cmap="YlOrRd", vmin=0, vmax=65, edgecolors="white", linewidth=1.2, alpha=0.88)
    for i in range(masked.shape[0]):
        for j in range(masked.shape[1]):
            v = masked[i, j]
            c = int(cnt_stat["statistic"][i, j])
            if not np.isnan(v):
                ax_pitch.text(bin_stat["cx"][i, j], bin_stat["cy"][i, j], f"{v:.0f}%\n(n={c})", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white" if v >= 38 else C_DARK, zorder=5)

    cbar = fig.colorbar(pcm, ax=ax_pitch, fraction=0.036, pad=0.02)
    cbar.set_label("Calibrated Optimal Commit Rate (%)", fontsize=9.5, fontweight="bold")
    ax_pitch.set_title("Defenders (CB + FB/WB): Calibrated Optimal Commit% by Pitch Zone\n(Attacking Left -> Right; Defended Goal at Right)", fontsize=11.2, pad=10)

    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.45)
    ax_cov = fig.add_subplot(gs_r[0, 0])
    cov_data = metrics["tactical_sanity_test"]["by_cover"]
    cov_keys = ["0", "1", "2+"]
    act_cov = [cov_data[k]["actual_commit_rate"] * 100 for k in cov_keys]
    opt_cov = [cov_data[k]["calibrated_opt_commit_rate"] * 100 for k in cov_keys]
    x_c = np.arange(3)
    w = 0.34
    b1 = ax_cov.bar(x_c - w / 2, act_cov, width=w, color=C_GRAY, alpha=0.82, label="Empirical Actual Commit%")
    b2 = ax_cov.bar(x_c + w / 2, opt_cov, width=w, color=C_TEAL, alpha=0.92, label="Calibrated Optimal Commit%")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_cov.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax_cov.set_xticks(x_c)
    ax_cov.set_xticklabels(["0 Cover\n(Isolated)", "1 Cover\nDefender", "2+ Cover\nDefenders"], fontsize=9.5)
    ax_cov.set_ylabel("Commit Rate (%)")
    ax_cov.set_ylim(0, 32)
    ax_cov.grid(axis="y", linestyle="--", alpha=0.35)
    ax_cov.spines["top"].set_visible(False)
    ax_cov.spines["right"].set_visible(False)
    ax_cov.legend(frameon=False, loc="upper right", fontsize=8.8)
    ax_cov.set_title("Cover-Defender Effect: Optimal Commit Scales with Goal-Side Cover", fontsize=10.8, pad=8)

    ax_role = fig.add_subplot(gs_r[1, 0])
    role_data = metrics["tactical_sanity_test"]["by_role"]
    roles = ["CB", "FB/WB", "CDM", "CM/AM", "ATT"]
    act_r = [role_data[r]["actual_commit_rate"] * 100 for r in roles]
    opt_r = [role_data[r]["calibrated_opt_commit_rate"] * 100 for r in roles]
    x_r = np.arange(len(roles))
    wr = 0.38
    b3 = ax_role.bar(x_r - wr / 2, act_r, width=wr, color=C_GRAY, alpha=0.82, label="Empirical Actual Commit%")
    b4 = ax_role.bar(x_r + wr / 2, opt_r, width=wr, color=C_BLUE, alpha=0.92, label="Calibrated Optimal Commit%")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_role.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_role.set_xticks(x_r)
    ax_role.set_xticklabels(roles, fontsize=9.5)
    ax_role.set_ylabel("Commit Rate (%)")
    ax_role.set_ylim(0, 44)
    ax_role.grid(axis="y", linestyle="--", alpha=0.35)
    ax_role.spines["top"].set_visible(False)
    ax_role.spines["right"].set_visible(False)
    ax_role.legend(frameon=False, loc="upper right", fontsize=8.8)
    ax_role.set_title("Role Stratification: Actual vs. Calibrated Optimal Commit Rate", fontsize=10.8, pad=8)

    fig.suptitle("Tactical Decision Boundaries on Held-Out Test Matches (v2 Strict Presser Attribution, n = 9,056)", fontsize=14, fontweight="bold", color=C_DARK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "fig2_tactical_decision_boundaries.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Full v2 10-Model Benchmark & 360 Cover Ablation (with 95% CIs)
# ---------------------------------------------------------------------------
def plot_fig3_model_benchmark(metrics: dict[str, Any]) -> None:
    m = dict(metrics["models_test"])
    s9_path = RESULTS_DIR / "session9_ablation_metrics.json"
    s9 = safe_load_json(s9_path) if s9_path.exists() else None
    if s9 and "4-Outcome No-Cover" in s9.get("two_by_two", {}):
        m["model_h2_nocover_4out"] = s9["two_by_two"]["4-Outcome No-Cover"]

    ordered = [
        ("Trivial Mean Baseline", "trivial_mean", C_GRAY),
        ("XGB No-Cover (Base, 30 cols)", "model_c_xgb_nocover", C_ORANGE),
        ("CatBoost Full (IPW)", "model_g_catboost_full", C_SKY),
        ("GATv2Conv-MSE 360 (CUDA)", "model_e_gat_mse", C_PURPLE),
        ("XGB Full (IPW, 52 cols)", "model_a_xgb_full", C_BLUE),
        ("2-Way Decomp Commit", "model_h1_decomp_2way", C_BLUE),
        ("Hybrid GAT+XGB (IPW)", "model_f_hybrid_gat_xgb", C_BLUE),
        ("4-Outcome No-Cover (30 cols)", "model_h2_nocover_4out", "#EA580C"),
        ("LightGBM Full (IPW)", "model_b_lgbm_full", C_BLUE),
        ("Val-Weighted Ensemble", "model_i_val_ensemble", "#0F766E"),
        ("4-Outcome Full (52 cols, Best)", "model_h2_decomp_4out", C_TEAL),
    ]
    ordered = [x for x in ordered if x[1] in m]

    labels = [x[0] for x in ordered]
    r_vals = [m[x[1]]["pearson_r"] for x in ordered]
    r2_vals = [m[x[1]]["r2"] for x in ordered]
    r_err_lo = [m[x[1]]["pearson_r"] - m[x[1]]["r_ci95"][0] for x in ordered]
    r_err_hi = [m[x[1]]["r_ci95"][1] - m[x[1]]["pearson_r"] for x in ordered]
    c_rmse = [m[x[1]]["commit_rmse"] for x in ordered]
    h_rmse = [m[x[1]]["hold_rmse"] for x in ordered]
    colors = [x[2] for x in ordered]

    fig = plt.figure(figsize=(17.0, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.34)

    ax_l = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(labels))
    bars = ax_l.barh(y_pos, r_vals, color=colors, height=0.64, alpha=0.92, edgecolor="white")
    ax_l.errorbar(r_vals, y_pos, xerr=[r_err_lo, r_err_hi], fmt="none", ecolor=C_DARK, elinewidth=1.2, capsize=3, alpha=0.75)

    for idx, (bar, r_v, r2_v, hi_e) in enumerate(zip(bars, r_vals, r2_vals, r_err_hi)):
        ax_l.text(
            r_v + hi_e + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"r={r_v:.4f} (R²={r2_v:.4f})",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if idx >= len(labels) - 2 else "normal",
            color=C_DARK,
        )

    rel_xgb = (m["model_a_xgb_full"]["pearson_r"] / m["model_c_xgb_nocover"]["pearson_r"] - 1.0) * 100.0
    rel_4out = (m["model_h2_decomp_4out"]["pearson_r"] / m["model_c_xgb_nocover"]["pearson_r"] - 1.0) * 100.0
    p_xgb = metrics["paired_bootstrap_significance"]["xgb_full_vs_nocover"]["r_improvement"]["p_value_one_sided"]
    p_ens = metrics["paired_bootstrap_significance"]["ensemble_vs_nocover"]["r_improvement"]["p_value_one_sided"]
    ax_l.annotate(
        f"Disentangled Lift vs. No-Cover:\nXGB Cover-Only: +{rel_xgb:.1f}% rel. r (p={p_xgb:.3f})\n4-Out (Decomp+Cover): +{rel_4out:.1f}% rel. r\nEnsemble (Arch+Cover): p={p_ens:.4f}",
        xy=(0.1582, 4),
        xytext=(0.205, -0.52),
        fontsize=7.6,
        fontweight="bold",
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#FEF3C7", edgecolor=C_YELLOW, linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.5, connectionstyle="arc3,rad=0.20"),
    )

    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(labels, fontsize=9.0)
    ax_l.set_xlabel("Held-Out Test Pearson r (with 95% Match-Block Bootstrap CI)", fontweight="bold")
    ax_l.set_xlim(0, 0.415)
    ax_l.set_ylim(-0.80, len(labels) - 0.35)
    ax_l.grid(axis="x", linestyle="--", alpha=0.35)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.set_title(f"v2 {len(labels)}-Model Predictive Signal (Pearson r & R²)", fontsize=11.5, pad=10)

    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.42)
    ax_cr = fig.add_subplot(gs_r[0, 0])
    best_c_key = min(m.keys(), key=lambda k: m[k]["commit_rmse"])
    cr_cols = [C_TEAL if x[1] == best_c_key else (C_GRAY if x[1] == "trivial_mean" else "#60A5FA") for x in ordered]
    bc = ax_cr.barh(y_pos, c_rmse, color=cr_cols, height=0.64, alpha=0.92)
    for idx, (bar, v) in enumerate(zip(bc, c_rmse)):
        tag = "  ★ BEST" if ordered[idx][1] == best_c_key else ""
        ax_cr.text(v + 0.00004, bar.get_y() + bar.get_height() / 2, f"{v:.5f}{tag}", va="center", ha="left", fontsize=8.0, fontweight="bold" if tag else "normal", color=C_TEAL if tag else C_DARK)
    ax_cr.set_yticks(y_pos)
    ax_cr.set_yticklabels(labels, fontsize=8.1)
    ax_cr.set_xlim(0.0500, 0.05225)
    ax_cr.set_xticks([0.0500, 0.0505, 0.0510, 0.0515, 0.0520])
    ax_cr.set_xlabel("Commit-Subset RMSE (Lower is Better)", fontsize=9)
    ax_cr.grid(axis="x", linestyle="--", alpha=0.35)
    ax_cr.spines["top"].set_visible(False)
    ax_cr.spines["right"].set_visible(False)
    ax_cr.set_title("Commit-Action Subset RMSE", fontsize=10.8, pad=6)

    ax_hr = fig.add_subplot(gs_r[1, 0])
    best_h_key = min(m.keys(), key=lambda k: m[k]["hold_rmse"])
    hr_cols = [C_TEAL if x[1] == best_h_key else (C_GRAY if x[1] == "trivial_mean" else "#93C5FD") for x in ordered]
    bh = ax_hr.barh(y_pos, h_rmse, color=hr_cols, height=0.64, alpha=0.92)
    for idx, (bar, v) in enumerate(zip(bh, h_rmse)):
        tag = "  ★ BEST" if ordered[idx][1] == best_h_key else ""
        ax_hr.text(v + 0.00003, bar.get_y() + bar.get_height() / 2, f"{v:.5f}{tag}", va="center", ha="left", fontsize=8.0, fontweight="bold" if tag else "normal", color=C_TEAL if tag else C_DARK)
    ax_hr.set_yticks(y_pos)
    ax_hr.set_yticklabels(labels, fontsize=8.1)
    ax_hr.set_xlim(0.0380, 0.03955)
    ax_hr.set_xlabel("Hold-Subset RMSE (Lower is Better)", fontsize=9)
    ax_hr.grid(axis="x", linestyle="--", alpha=0.35)
    ax_hr.spines["top"].set_visible(False)
    ax_hr.spines["right"].set_visible(False)
    ax_hr.set_title("Hold-Action Subset RMSE", fontsize=10.8, pad=6)

    fig.suptitle("v2 Model Benchmark & 360 Cover Ablation on Held-Out Test Set (35 Unseen Matches)", fontsize=14, fontweight="bold", color=C_DARK, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig3_model_benchmark_ablation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: Empirical Bayes Defender DDQ Leaderboard
# ---------------------------------------------------------------------------
def plot_fig4_ddq_leaderboard(ddq_df: pd.DataFrame) -> None:
    def_df = ddq_df[ddq_df["primary_role"].isin(["CB", "FB/WB", "CDM"])].copy()
    def_df = def_df.sort_values("eb_ddq_epv_saved", ascending=False).reset_index(drop=True)

    combined = pd.concat([def_df.head(10), def_df.tail(10)], ignore_index=True).iloc[::-1].reset_index(drop=True)
    y_pos = np.concatenate([np.arange(10, dtype=float), np.arange(10, dtype=float) + 11.4])
    vals = combined["eb_ddq_epv_saved"].to_numpy()
    ses = combined["ddq_se"].to_numpy()
    colors = [C_TEAL if v >= 0 else C_ORANGE for v in vals]

    fig, ax = plt.subplots(figsize=(14.0, 9.8))
    ax.hlines(y=y_pos, xmin=0, xmax=vals, color=colors, linewidth=2.8, alpha=0.88, zorder=3)
    ax.scatter(vals, y_pos, color=colors, s=95, edgecolor="white", linewidth=1.2, zorder=4)
    ax.axvline(0.0, color=C_DARK, linewidth=1.2, zorder=2)

    ax.axhline(10.2, color="#9CA3AF", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(-0.0044, 10.45, "▲ Top 10 Defenders (Highest Empirical Bayes DDQ)", ha="left", va="bottom", fontsize=9.2, fontweight="bold", color=C_TEAL)
    ax.text(0.0036, 9.95, "▼ Bottom 10 Defenders (Highest Decision Cost)", ha="right", va="top", fontsize=9.2, fontweight="bold", color=C_ORANGE)

    def short_name(name: str) -> str:
        s = name.replace("''", "'")
        if len(s) > 24:
            parts = s.split()
            if len(parts) >= 3:
                return f"{parts[0]} {parts[-1]}"
        return s

    y_labels = [f"{short_name(r['player_name'])}  ({r['primary_role']}, {r['team_name']})" for _, r in combined.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.2)

    for y_val, (_, r) in zip(y_pos, combined.iterrows()):
        v = float(r["eb_ddq_epv_saved"])
        n_eng = int(r["n_engagements"])
        align_pct = float(r["alignment_rate"]) * 100.0
        txt = f"{v:+.4f}  (n={n_eng}, align={align_pct:.0f}%)"
        if v >= 0:
            ax.text(v + 0.00012, y_val, txt, va="center", ha="left", fontsize=8.3, color=C_DARK)
        else:
            ax.text(v - 0.00012, y_val, txt, va="center", ha="right", fontsize=8.3, color=C_DARK)

    ax.set_xlim(-0.0046, 0.0038)
    ax.set_xlabel("Empirical Bayes Shrunk DDQ EPV Saved per Pressure Engagement (5-Fold Match-Grouped OOF)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "Robust Defensive Decision Quality (EB-DDQ) Leaderboard: Top 10 vs. Bottom 10 Defenders\n"
        "(CB, FB/WB, CDM with n >= 30 Engagements across 4 StatsBomb 360 Tournaments; 421 Eligible Defenders)",
        fontsize=12.5, fontweight="bold", color=C_DARK, pad=14,
    )
    plt.tight_layout()
    out = FIG_DIR / "fig4_defender_ddq_leaderboard.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 5: Causal Balance (Love Plot), AIPW Off-Policy Value & Generalization
# ---------------------------------------------------------------------------
def plot_fig5_causal_validation(metrics: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2))

    # Panel A: IPW Covariate Balance Love Plot (|SMD| Before vs After)
    ax0 = axes[0]
    smd_dict = metrics["propensity"]["smd_by_covariate"]
    cov_names = list(smd_dict.keys())
    before = [smd_dict[c]["before"] for c in cov_names]
    after = [smd_dict[c]["after"] for c in cov_names]
    order = np.argsort(before)
    cov_label_map = {"local_num_adv_10m": "local num adv (10 yd)"}
    cov_sorted = [cov_label_map.get(cov_names[i], cov_names[i].replace("_", " ")) for i in order]
    b_sorted = [before[i] for i in order]
    a_sorted = [after[i] for i in order]
    y0 = np.arange(len(cov_sorted))

    ax0.hlines(y=y0, xmin=a_sorted, xmax=b_sorted, color="#CBD5E1", linewidth=2.0, zorder=2)
    ax0.scatter(b_sorted, y0, color=C_ORANGE, s=85, label="Before IPW", zorder=4)
    ax0.scatter(a_sorted, y0, color=C_TEAL, s=85, label="After Stabilized IPW", zorder=5)
    ax0.axvline(0.10, color=C_DARK, linestyle="--", linewidth=1.2, label="|SMD| = 0.10 Threshold")
    ax0.set_yticks(y0)
    ax0.set_yticklabels(cov_sorted, fontsize=8.8)
    ax0.set_xlabel("Absolute Standardized Mean Difference (|SMD|)", fontweight="bold")
    ax0.set_xlim(-0.005, 0.27)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=False, loc="lower right", fontsize=8.4)
    ax0.set_title(
        f"A. IPW Covariate Balance (Love Plot)\nMean |SMD|: {metrics['propensity']['smd_before_mean']:.3f} -> {metrics['propensity']['smd_after_mean']:.3f}",
        fontsize=10.8, pad=10,
    )

    # Panel B: AIPW Off-Policy Value Evaluation (95% Match-Block Bootstrap CIs)
    ax1 = axes[1]
    op = metrics["offpolicy_aipw_test"]
    p_keys = [
        "Always Hold",
        "Observed Defender Policy",
        "Our Policy (Val-P80 Calibrated)",
        "R-Learner Policy (Val-P80)",
        next(k for k in op.keys() if k.startswith("Our Policy (Val-Opt")),
    ]
    p_labels = [
        f"Always Hold\n(0% commit)",
        f"Observed Defenders\n({op['Observed Defender Policy']['commit_rate']*100:.1f}% commit)",
        f"Ensemble Policy\n({op['Our Policy (Val-P80 Calibrated)']['commit_rate']*100:.1f}% commit)",
        f"R-Learner Policy\n({op['R-Learner Policy (Val-P80)']['commit_rate']*100:.1f}% commit)",
        f"Val-Opt AIPW\n({op[p_keys[-1]]['commit_rate']*100:.1f}% commit)",
    ]
    means = [op[k]["mean"] for k in p_keys]
    lo = [op[k]["mean"] - op[k]["ci_low"] for k in p_keys]
    hi = [op[k]["ci_high"] - op[k]["mean"] for k in p_keys]
    p_cols = [C_GRAY, C_ORANGE, C_TEAL, C_BLUE, C_PURPLE]
    y1 = np.arange(len(p_keys))

    ax1.barh(y1, means, color=p_cols, height=0.55, alpha=0.88)
    ax1.errorbar(means, y1, xerr=[lo, hi], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=4)
    ax1.axvline(op["Observed Defender Policy"]["mean"], color=C_ORANGE, linestyle=":", linewidth=1.3, alpha=0.8)
    for idx, (m_v, h_e) in enumerate(zip(means, hi)):
        ax1.text(m_v + h_e + 0.00018, idx, f"{m_v:+.4f}", va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_DARK)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(p_labels, fontsize=8.6)
    ax1.set_xlabel("Test AIPW Expected delta_epv Allowed (Lower = Better)", fontweight="bold")
    ax1.set_xlim(-0.0014, 0.0060)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("B. Exploratory AIPW Off-Policy Value\n(95% Match-Block CIs; Static-360 Caveat)", fontsize=10.8, pad=10)

    # Panel C: Multi-Horizon (3s/6s/10s) & Unseen-Tournament (LOTO Euro 2024) Ablation
    ax2 = axes[2]
    hz = metrics["horizon_sensitivity"]
    loto = metrics["loto_unseen_euro_2024"]
    regimes = ["3s Horizon\n(Test Split)", "6s Horizon\n(Primary)", "10s Horizon\n(Test Split)", "Unseen Euro 2024\n(LOTO, 51 matches)"]
    r_noc = [hz["3s"]["xgb_nocover"]["pearson_r"], hz["6s"]["xgb_nocover"]["pearson_r"], hz["10s"]["xgb_nocover"]["pearson_r"], loto["xgb_nocover"]["pearson_r"]]
    r_ful = [hz["3s"]["xgb_full"]["pearson_r"], hz["6s"]["xgb_full"]["pearson_r"], hz["10s"]["xgb_full"]["pearson_r"], loto["xgb_full"]["pearson_r"]]

    x2 = np.arange(len(regimes))
    w2 = 0.35
    b_nc = ax2.bar(x2 - w2 / 2, r_noc, width=w2, color=C_ORANGE, alpha=0.85, label="XGB No-Cover (Base)")
    b_fl = ax2.bar(x2 + w2 / 2, r_ful, width=w2, color=C_TEAL, alpha=0.92, label="XGB Full (360 Cover)")
    for bars in (b_nc, b_fl):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(regimes, fontsize=8.5)
    ax2.set_ylabel("Out-of-Sample Pearson r", fontweight="bold")
    ax2.set_ylim(0, 0.255)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax2.set_title("C. Robustness Across Horizons & Unseen Euro 2024\n(Positive Point-Estimate Cover Lift Across Regimes)", fontsize=10.8, pad=10)

    fig.suptitle("Causal Covariate Balance, Exploratory Off-Policy Valuation & Out-of-Tournament Generalization", fontsize=14, fontweight="bold", color=C_DARK, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig5_causal_validation_and_generalization.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    metrics = safe_load_json(RESULTS_DIR / "metrics.json")
    ddq_df = pd.read_csv(RESULTS_DIR / "player_ddq.csv")
    if metrics is None:
        print("[FATAL] Missing results/metrics.json")
        return 1

    plot_fig1_freeze_frames(test_df)
    plot_fig2_tactical_boundaries(test_df, metrics)
    plot_fig3_model_benchmark(metrics)
    plot_fig4_ddq_leaderboard(ddq_df)
    plot_fig5_causal_validation(metrics)

    print("\n--- Generated Figure Verification (All 5 Figures) ---")
    for fname in [
        "fig1_freeze_frame_decisions.png",
        "fig2_tactical_decision_boundaries.png",
        "fig3_model_benchmark_ablation.png",
        "fig4_defender_ddq_leaderboard.png",
        "fig5_causal_validation_and_generalization.png",
    ]:
        p = FIG_DIR / fname
        size_kb = p.stat().st_size / 1024.0
        img = plt.imread(p)
        print(f"  {fname:<46} | {size_kb:7.1f} KB | shape={img.shape[1]}x{img.shape[0]} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
