"""Session 4: Publication-Ready 300-DPI Evaluation Figures for Commit-or-Contain.

Reads strictly from:
  - data/processed/test_predictions.parquet
  - data/processed/engagements.parquet
  - data/raw/statsbomb_360/three-sixty/<match_id>.json (only for the 2 Fig 1 examples)
  - results/metrics.json
  - results/player_ddq.csv

Generates 4 publication-grade 300-DPI figures in results/figures/:
  1. fig1_freeze_frame_decisions.png
  2. fig2_tactical_decision_boundaries.png
  3. fig3_model_benchmark_ablation.png
  4. fig4_defender_ddq_leaderboard.png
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
# Paths & Global Styling
# ---------------------------------------------------------------------------
PROCESSED_DIR = Path("data/processed")
RAW_TS_DIR = Path("data/raw/statsbomb_360/three-sixty")
RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

PITCH_X = 120.0
PITCH_Y = 80.0

# Colorblind-safe palette (Okabe-Ito inspired)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"
C_LIGHT_BG = "#F9FAFB"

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
    # Select strong COMMIT example (Alidu Seidu, Ghana FB/WB, 2 cover defenders, turnover)
    # and strong HOLD example (William Saliba, France CB, 0 cover defenders, isolated wide)
    commit_ev_id = "8c43f6b9-d740-4a74-ad48-139f40c65d8f"
    hold_ev_id = "06b208f7-7491-4737-9b83-5d3f68471f0c"

    c_rows = test_df[test_df["event_id"] == commit_ev_id]
    h_rows = test_df[test_df["event_id"] == hold_ev_id]

    if len(c_rows) == 0:
        p95 = test_df["calibrated_adv"].quantile(0.95)
        c_rows = test_df[(test_df["calibrated_adv"] >= p95) & (test_df["n_cover_goal_side"] >= 2)].sort_values(
            "calibrated_adv", ascending=False
        )
    if len(h_rows) == 0:
        h_rows = test_df[(test_df["n_cover_goal_side"] == 0) & (test_df["defender_role"] == "CB")].sort_values(
            "calibrated_adv", ascending=True
        )

    examples = [
        (c_rows.iloc[0], "RECOMMENDED: COMMIT / TACKLE", C_TEAL),
        (h_rows.iloc[0], "RECOMMENDED: HOLD / CONTAIN", C_ORANGE),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="#F4F7F5",
        line_color="#9CA3AF",
        linewidth=1.1,
        goal_type="box",
    )

    for ax, (row, rec_banner, accent) in zip(axes, examples):
        pitch.draw(ax=ax)
        mid = int(row["match_id"])
        ev_id = str(row["event_id"])
        frame = load_single_freeze_frame(mid, ev_id)

        presser_x, presser_y = float(row["presser_x"]), float(row["presser_y"])
        ball_x, ball_y = float(row["ball_x"]), float(row["ball_y"])

        if frame is not None:
            # Plot visible area polygon (flipped to attacking-right frame)
            va = frame.get("visible_area") or []
            if len(va) >= 6:
                n_pts = len(va) // 2
                poly_pts = [flip_xy(va[2 * k], va[2 * k + 1]) for k in range(n_pts)]
                poly = mpatches.Polygon(
                    poly_pts,
                    closed=True,
                    facecolor="#DBEAFE",
                    edgecolor="#93C5FD",
                    alpha=0.35,
                    linewidth=1.0,
                    zorder=1,
                )
                ax.add_patch(poly)

            # Plot all visible players
            cover_pts: list[tuple[float, float]] = []
            for p in frame.get("freeze_frame", []):
                ploc = p.get("location")
                if not ploc or len(ploc) < 2:
                    continue
                px, py = flip_xy(ploc[0], ploc[1])
                is_def = bool(p.get("teammate"))
                is_act = bool(p.get("actor"))
                if is_act:
                    continue
                if is_def:
                    is_cover = (px > presser_x) and (math.hypot(px - presser_x, py - presser_y) <= 25.0)
                    if is_cover:
                        cover_pts.append((px, py))
                        ax.scatter(
                            px, py, s=135, facecolor=C_TEAL, edgecolor="white",
                            linewidth=1.6, zorder=5,
                        )
                    else:
                        ax.scatter(
                            px, py, s=90, facecolor=C_BLUE, edgecolor="white",
                            linewidth=1.2, alpha=0.85, zorder=4,
                        )
                else:
                    ax.scatter(
                        px, py, s=90, facecolor=C_ORANGE, edgecolor="white",
                        linewidth=1.2, alpha=0.85, zorder=4,
                    )

            # Dashed cover lines from presser to goal-side cover teammates
            for cx, cy in cover_pts:
                ax.plot(
                    [presser_x, cx],
                    [presser_y, cy],
                    linestyle="--",
                    color=C_TEAL,
                    linewidth=2.0,
                    alpha=0.9,
                    zorder=3,
                )
                # Also thin line toward defended goal (120, 40)
                ax.plot(
                    [cx, 120.0],
                    [cy, 40.0],
                    linestyle=":",
                    color=C_TEAL,
                    linewidth=1.0,
                    alpha=0.45,
                    zorder=2,
                )

        # Ball-carrier highlight & line to presser
        ax.plot([ball_x, presser_x], [ball_y, presser_y], color=C_DARK, linewidth=1.6, zorder=4)
        ax.scatter(
            ball_x, ball_y, s=210, marker="*", facecolor=C_YELLOW,
            edgecolor=C_DARK, linewidth=1.2, zorder=7,
        )
        # Pressing defender highlight
        ax.scatter(
            presser_x, presser_y, s=180, facecolor=C_BLUE,
            edgecolor=C_DARK, linewidth=2.2, zorder=6,
        )

        # Attack direction arrow at top-left
        ax.annotate(
            "",
            xy=(34, 6),
            xytext=(10, 6),
            arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.6),
            zorder=8,
        )
        ax.text(22, 10.2, "Attack Direction (Defended Goal ->)", ha="center", va="bottom", fontsize=8.5, color=C_DARK, fontweight="bold")

        # Clean callout box placed on the open left half (x in [4, 52], y in [48, 76])
        actual_lbl = "Commit" if int(row["action"]) == 1 else "Hold"
        outcome_lbl = str(row["outcome_reason"]).replace("_", " ").title()
        callout = (
            f"{rec_banner}\n"
            f"EV(Commit): {row['ev_commit']:+.4f}  |  EV(Hold): {row['ev_hold']:+.4f}\n"
            f"Calibrated Adv: {row['calibrated_adv']:+.4f}  (tau = {row['tau_val_p80']:.4f})\n"
            f"Goal-Side Cover: {int(row['n_cover_goal_side'])}  |  GAT Cover Attn: {row['gat_mean_cover_attn']:.4f}\n"
            f"Actual: {actual_lbl} -> {outcome_lbl} (delta_epv = {row['delta_epv']:+.4f})"
        )
        ax.text(
            4.5,
            75.5,
            callout,
            fontsize=8.6,
            va="bottom",
            ha="left",
            color=C_DARK,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.55",
                facecolor="white",
                edgecolor=accent,
                linewidth=2.0,
                alpha=0.95,
            ),
            zorder=9,
        )

        title_str = (
            f"{row['player_name']} ({row['team_name']}, {row['defender_role']}) — "
            f"{row['competition']} {row['season']} ({int(row['minute'])}')"
        )
        ax.set_title(title_str, fontsize=11.2, fontweight="bold", color=C_DARK, pad=10)

    # Shared clean legend at bottom
    legend_handles = [
        plt.Line2D([0], [0], marker="*", color="w", label="Ball Carrier", markerfacecolor=C_YELLOW, markeredgecolor=C_DARK, markersize=13),
        plt.Line2D([0], [0], marker="o", color="w", label="Pressing Defender", markerfacecolor=C_BLUE, markeredgecolor=C_DARK, markeredgewidth=1.8, markersize=10),
        plt.Line2D([0], [0], marker="o", color="w", label="Goal-Side Cover (<=25m)", markerfacecolor=C_TEAL, markeredgecolor="white", markersize=10),
        plt.Line2D([0], [0], marker="o", color="w", label="Other Defender", markerfacecolor=C_BLUE, markeredgecolor="white", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Attacking Option", markerfacecolor=C_ORANGE, markeredgecolor="white", markersize=8),
        mpatches.Patch(facecolor="#DBEAFE", edgecolor="#93C5FD", alpha=0.5, label="360 Visible Area"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=9.2,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Counterfactual 360 Freeze-Frame Decisions: How Goal-Side Cover Flips Commit vs. Contain",
        fontsize=14,
        fontweight="bold",
        color=C_DARK,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out_path = FIG_DIR / "fig1_freeze_frame_decisions.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: Tactical Decision Boundaries (Pitch Heatmap + Cover/Role Bars)
# ---------------------------------------------------------------------------
def plot_fig2_tactical_boundaries(test_df: pd.DataFrame, metrics: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.5, 6.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

    # Left panel: 6x4 Pitch Heatmap of Calibrated OptCommit% for Defenders (CB + FB/WB)
    ax_pitch = fig.add_subplot(gs[0, 0])
    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="#F8FAFC",
        line_color="#374151",
        linewidth=1.1,
    )
    pitch.draw(ax=ax_pitch)

    def_df = test_df[test_df["defender_role"].isin(["CB", "FB/WB"])].copy()
    bin_stat = pitch.bin_statistic(
        def_df["ball_x"],
        def_df["ball_y"],
        values=def_df["optimal_action"] * 100.0,
        statistic="mean",
        bins=(6, 4),
    )
    count_stat = pitch.bin_statistic(
        def_df["ball_x"],
        def_df["ball_y"],
        statistic="count",
        bins=(6, 4),
    )
    # Mask very sparse cells (< 10 engagements) to avoid noisy corners in opponent box
    masked_vals = np.where(count_stat["statistic"] >= 10, bin_stat["statistic"], np.nan)
    bin_stat["statistic"] = masked_vals

    pcm = pitch.heatmap(bin_stat, ax=ax_pitch, cmap="YlOrRd", vmin=0, vmax=65, edgecolors="white", linewidth=1.2, alpha=0.88)
    # Clean percentage labels inside non-NaN cells
    cx = bin_stat["cx"]
    cy = bin_stat["cy"]
    for i in range(masked_vals.shape[0]):
        for j in range(masked_vals.shape[1]):
            val = masked_vals[i, j]
            cnt = int(count_stat["statistic"][i, j])
            if not np.isnan(val):
                txt_color = "white" if val >= 38 else C_DARK
                ax_pitch.text(
                    cx[i, j],
                    cy[i, j],
                    f"{val:.0f}%\n(n={cnt})",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=txt_color,
                    zorder=5,
                )

    cbar = fig.colorbar(pcm, ax=ax_pitch, fraction=0.036, pad=0.02)
    cbar.set_label("Calibrated Optimal Commit Rate (%)", fontsize=9.5, fontweight="bold")
    ax_pitch.set_title(
        "Defenders (CB + FB/WB): Calibrated Optimal Commit% by Pitch Zone\n(Attacking Left -> Right; Defended Goal at Right)",
        fontsize=11.2,
        pad=10,
    )

    # Right panel: Split into two stacked horizontal/vertical grouped bar charts (Cover Count & Role)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.45)

    # Top-right: By n_cover_goal_side (0, 1, 2+)
    ax_cov = fig.add_subplot(gs_right[0, 0])
    cov_data = metrics["tactical_sanity_test"]["by_cover"]
    cov_labels = ["0 Cover\n(Isolated)", "1 Cover\nDefender", "2+ Cover\nDefenders"]
    cov_keys = ["0", "1", "2+"]
    act_cov = [cov_data[k]["actual_commit_rate"] * 100 for k in cov_keys]
    opt_cov = [cov_data[k]["calibrated_opt_commit_rate"] * 100 for k in cov_keys]

    x_cov = np.arange(len(cov_keys))
    w = 0.34
    b1 = ax_cov.bar(x_cov - w / 2, act_cov, width=w, color=C_GRAY, alpha=0.82, label="Empirical Actual Commit%")
    b2 = ax_cov.bar(x_cov + w / 2, opt_cov, width=w, color=C_TEAL, alpha=0.92, label="Calibrated Optimal Commit%")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_cov.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax_cov.set_xticks(x_cov)
    ax_cov.set_xticklabels(cov_labels, fontsize=9.5)
    ax_cov.set_ylabel("Commit Rate (%)")
    ax_cov.set_ylim(0, 34)
    ax_cov.grid(axis="y", linestyle="--", alpha=0.35)
    ax_cov.spines["top"].set_visible(False)
    ax_cov.spines["right"].set_visible(False)
    ax_cov.legend(frameon=False, loc="upper right", fontsize=8.8)
    ax_cov.set_title("Cover-Defender Effect: Optimal Commit Scales with Goal-Side Cover", fontsize=10.8, pad=8)

    # Bottom-right: By defender_role
    ax_role = fig.add_subplot(gs_right[1, 0])
    role_data = metrics["tactical_sanity_test"]["by_role"]
    roles = ["CB", "FB/WB", "CDM", "CM/AM", "ATT"]
    act_role = [role_data[r]["actual_commit_rate"] * 100 for r in roles]
    opt_role = [role_data[r]["calibrated_opt_commit_rate"] * 100 for r in roles]

    x_role = np.arange(len(roles))
    w_role = 0.38
    b3 = ax_role.bar(x_role - w_role / 2, act_role, width=w_role, color=C_GRAY, alpha=0.82, label="Empirical Actual Commit%")
    b4 = ax_role.bar(x_role + w_role / 2, opt_role, width=w_role, color=C_BLUE, alpha=0.92, label="Calibrated Optimal Commit%")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_role.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax_role.set_xticks(x_role)
    ax_role.set_xticklabels(roles, fontsize=9.5)
    ax_role.set_ylabel("Commit Rate (%)")
    ax_role.set_ylim(0, 48)
    ax_role.grid(axis="y", linestyle="--", alpha=0.35)
    ax_role.spines["top"].set_visible(False)
    ax_role.spines["right"].set_visible(False)
    ax_role.legend(frameon=False, loc="upper right", fontsize=8.8)
    ax_role.set_title("Role Stratification: Actual vs. Calibrated Optimal Commit Rate", fontsize=10.8, pad=8)

    fig.suptitle(
        "Tactical Decision Boundaries on Held-Out Test Matches (n = 9,056 Outfield Engagements)",
        fontsize=14,
        fontweight="bold",
        color=C_DARK,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = FIG_DIR / "fig2_tactical_decision_boundaries.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: Model Benchmark & No-Cover Ablation
# ---------------------------------------------------------------------------
def plot_fig3_model_benchmark(metrics: dict[str, Any]) -> None:
    m = metrics["models_test"]
    ordered = [
        ("Trivial Mean Baseline", "trivial_mean", C_GRAY),
        ("LGBM Full (IPW)", "model_b_lgbm_full", C_SKY),
        ("XGB No-Cover (Base)", "model_c_xgb_nocover", C_ORANGE),
        ("GAT-MSE 360 (CUDA)", "model_e_gat_mse_360", C_PURPLE),
        ("Hybrid GAT+XGB (IPW)", "model_f_hybrid_gat_xgb", C_BLUE),
        ("XGB Full (IPW)", "model_a_xgb_full", C_BLUE),
        ("Decomposed Commit + XGB Hold", "decomposed_commit_xgb_hold", C_TEAL),
    ]

    labels = [x[0] for x in ordered]
    r_vals = [m[x[1]]["pearson_r"] for x in ordered]
    r2_vals = [m[x[1]]["r2"] for x in ordered]
    c_rmse = [m[x[1]]["commit_rmse"] for x in ordered]
    h_rmse = [m[x[1]]["hold_rmse"] for x in ordered]
    colors = [x[2] for x in ordered]

    fig = plt.figure(figsize=(16, 7.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # Left panel: Pearson r horizontal bar chart with R2 annotations
    ax_l = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(labels))
    bars = ax_l.barh(y_pos, r_vals, color=colors, height=0.62, alpha=0.92, edgecolor="white")
    for idx, (bar, r_v, r2_v) in enumerate(zip(bars, r_vals, r2_vals)):
        ax_l.text(
            r_v + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"r = {r_v:.4f}  (R² = {r2_v:.4f})",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if idx == len(labels) - 1 else "normal",
            color=C_DARK,
        )

    # Callout box placed cleanly in empty bottom-right space next to Trivial Baseline
    rel_gain = (m["model_a_xgb_full"]["pearson_r"] / m["model_c_xgb_nocover"]["pearson_r"] - 1.0) * 100.0
    ax_l.annotate(
        f"360 Cover Ablation Gain:\nXGB Full vs. No-Cover\n+{rel_gain:.1f}% relative Pearson r\n(+0.0033 R²)",
        xy=(0.1467, 5),
        xytext=(0.140, -0.35),
        fontsize=8.5,
        fontweight="bold",
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF3C7", edgecolor=C_YELLOW, linewidth=1.5),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.6, connectionstyle="arc3,rad=0.22"),
    )

    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(labels, fontsize=9.5)
    ax_l.set_xlabel("Held-Out Test Pearson Correlation (r)", fontweight="bold")
    ax_l.set_xlim(0, 0.245)
    ax_l.set_ylim(-0.75, 6.65)
    ax_l.grid(axis="x", linestyle="--", alpha=0.35)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.set_title("Overall Predictive Signal (Pearson r & R²)", fontsize=11.5, pad=10)

    # Right panel: Two stacked zoomed horizontal bar charts (CommitRMSE top, HoldRMSE bottom)
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.42)

    # CommitRMSE (lower is better; highlight GAT-MSE best at 0.05534)
    ax_cr = fig.add_subplot(gs_r[0, 0])
    cr_colors = [C_PURPLE if x[1] == "model_e_gat_mse_360" else ("#9CA3AF" if x[1] == "trivial_mean" else "#60A5FA") for x in ordered]
    bars_c = ax_cr.barh(y_pos, c_rmse, color=cr_colors, height=0.62, alpha=0.92)
    for idx, (bar, v) in enumerate(zip(bars_c, c_rmse)):
        tag = "  ★ BEST" if ordered[idx][1] == "model_e_gat_mse_360" else ""
        ax_cr.text(v + 0.00004, bar.get_y() + bar.get_height() / 2, f"{v:.5f}{tag}", va="center", ha="left", fontsize=8.4, fontweight="bold" if tag else "normal", color=C_PURPLE if tag else C_DARK)
    ax_cr.set_yticks(y_pos)
    ax_cr.set_yticklabels(labels, fontsize=8.6)
    ax_cr.set_xlim(0.0550, 0.05655)
    ax_cr.set_xlabel("Commit-Subset RMSE (Lower is Better)", fontsize=9)
    ax_cr.grid(axis="x", linestyle="--", alpha=0.35)
    ax_cr.spines["top"].set_visible(False)
    ax_cr.spines["right"].set_visible(False)
    ax_cr.set_title("Commit-Action Subset RMSE (GAT-MSE Wins)", fontsize=10.8, pad=6)

    # HoldRMSE (lower is better; highlight Hybrid GAT+XGB best at 0.03649)
    ax_hr = fig.add_subplot(gs_r[1, 0])
    hr_colors = [C_BLUE if x[1] == "model_f_hybrid_gat_xgb" else ("#9CA3AF" if x[1] == "trivial_mean" else "#93C5FD") for x in ordered]
    bars_h = ax_hr.barh(y_pos, h_rmse, color=hr_colors, height=0.62, alpha=0.92)
    for idx, (bar, v) in enumerate(zip(bars_h, h_rmse)):
        tag = "  ★ BEST" if ordered[idx][1] == "model_f_hybrid_gat_xgb" else ""
        ax_hr.text(v + 0.000025, bar.get_y() + bar.get_height() / 2, f"{v:.5f}{tag}", va="center", ha="left", fontsize=8.4, fontweight="bold" if tag else "normal", color=C_BLUE if tag else C_DARK)
    ax_hr.set_yticks(y_pos)
    ax_hr.set_yticklabels(labels, fontsize=8.6)
    ax_hr.set_xlim(0.0363, 0.03735)
    ax_hr.set_xlabel("Hold-Subset RMSE (Lower is Better)", fontsize=9)
    ax_hr.grid(axis="x", linestyle="--", alpha=0.35)
    ax_hr.spines["top"].set_visible(False)
    ax_hr.spines["right"].set_visible(False)
    ax_hr.set_title("Hold-Action Subset RMSE (Hybrid GAT+XGB Wins)", fontsize=10.8, pad=6)

    fig.suptitle(
        "Model Benchmark & 360 Cover-Feature Ablation on Held-Out Test Set (35 Unseen Matches)",
        fontsize=14,
        fontweight="bold",
        color=C_DARK,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "fig3_model_benchmark_ablation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 4: Defender DDQ Leaderboard (Top 10 vs. Bottom 10)
# ---------------------------------------------------------------------------
def plot_fig4_ddq_leaderboard(ddq_df: pd.DataFrame) -> None:
    def_df = ddq_df[ddq_df["primary_role"].isin(["CB", "FB/WB", "CDM"])].copy()
    def_df = def_df.sort_values("mean_ddq_epv_saved", ascending=False).reset_index(drop=True)

    top10 = def_df.head(10).copy()
    bot10 = def_df.tail(10).copy()
    combined = pd.concat([top10, bot10], ignore_index=True)
    # Reverse order so Top #1 is at the top of the plot
    combined = combined.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13.8, 9.8))
    # Insert a clean 1.4-unit vertical gap between Bottom 10 (y=0..9) and Top 10 (y=11.4..20.4)
    y_pos = np.concatenate([np.arange(10, dtype=float), np.arange(10, dtype=float) + 11.4])
    vals = combined["mean_ddq_epv_saved"].to_numpy()
    colors = [C_TEAL if v >= 0 else C_ORANGE for v in vals]

    # Lollipop stems + dots
    ax.hlines(y=y_pos, xmin=0, xmax=vals, color=colors, linewidth=2.8, alpha=0.88, zorder=3)
    ax.scatter(vals, y_pos, color=colors, s=95, edgecolor="white", linewidth=1.2, zorder=4)
    ax.axvline(0.0, color=C_DARK, linewidth=1.2, linestyle="-", zorder=2)

    # Clean separator band between Bottom 10 and Top 10
    ax.axhline(10.2, color="#9CA3AF", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(-0.0148, 10.45, "▲ Top 10 Defenders (Highest Decision Quality)", ha="left", va="bottom", fontsize=9.2, fontweight="bold", color=C_TEAL)
    ax.text(0.0128, 9.95, "▼ Bottom 10 Defenders (Highest Decision Cost)", ha="right", va="top", fontsize=9.2, fontweight="bold", color=C_ORANGE)

    # Shorten overly long multi-part names cleanly for readability
    def short_name(name: str) -> str:
        s = name.replace("''", "'")
        if len(s) > 24:
            parts = s.split()
            if len(parts) >= 3:
                return f"{parts[0]} {parts[-2]} {parts[-1]}" if len(f"{parts[0]} {parts[-2]} {parts[-1]}") <= 26 else f"{parts[0]} {parts[-1]}"
        return s

    y_labels = [
        f"{short_name(r['player_name'])}  ({r['primary_role']}, {r['team_name']})"
        for _, r in combined.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.2)

    # Annotate value + n + alignment% cleanly outside each lollipop
    for y_val, (_, r) in zip(y_pos, combined.iterrows()):
        v = float(r["mean_ddq_epv_saved"])
        n_eng = int(r["n_engagements"])
        align_pct = float(r["alignment_rate"]) * 100.0
        txt = f"{v:+.4f}  (n={n_eng}, align={align_pct:.0f}%)"
        if v >= 0:
            ax.text(v + 0.00035, y_val, txt, va="center", ha="left", fontsize=8.3, color=C_DARK)
        else:
            ax.text(v - 0.00035, y_val, txt, va="center", ha="right", fontsize=8.3, color=C_DARK)

    ax.set_xlim(-0.0155, 0.0132)
    ax.set_xlabel("Calibrated Mean DDQ EPV Saved per Pressure Engagement (5-Fold Match-Grouped OOF)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "Defensive Decision Quality (DDQ) Leaderboard: Top 10 vs. Bottom 10 Defenders\n"
        "(CB, FB/WB, CDM with n >= 30 Engagements across 4 StatsBomb 360 Tournaments; 421 Eligible Defenders)",
        fontsize=12.5,
        fontweight="bold",
        color=C_DARK,
        pad=14,
    )

    plt.tight_layout()
    out_path = FIG_DIR / "fig4_defender_ddq_leaderboard.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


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

    print("\n--- Generated Figure Verification ---")
    for fname in [
        "fig1_freeze_frame_decisions.png",
        "fig2_tactical_decision_boundaries.png",
        "fig3_model_benchmark_ablation.png",
        "fig4_defender_ddq_leaderboard.png",
    ]:
        p = FIG_DIR / fname
        size_kb = p.stat().st_size / 1024.0
        img = plt.imread(p)
        print(f"  {fname:<42} | {size_kb:7.1f} KB | shape={img.shape[1]}x{img.shape[0]} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
