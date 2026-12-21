"""Session 8: Generate Poster-Native Vector EDA PDFs & Table 1 Summary Statistics.

Matches poster/figures/sample_plots.py exact font (cmr10), column width (10.8 in),
and color palette (accent=#006F94 teal, second=#C2500C rust orange, neutral gray).

Outputs:
  - poster/figures/eda_pitch_map.pdf     (vector PDF, < 500 KB)
  - poster/figures/eda_cover_outcome.pdf (vector PDF, < 300 KB)
  - Prints exact Table 1 statistics for poster/poster.tex
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

logging.getLogger("fontTools").setLevel(logging.ERROR)

PROCESSED_PARQUET = Path("data/processed/engagements.parquet")
OUT_DIR = Path("poster/figures")

# Exact poster palette & typography from sample_plots.py
ACCENT = "#006F94"   # teal (Hold / primary series)
SECOND = "#C2500C"   # rust orange (Commit / highlight)
INK = "#18181C"
SOFT = "#5C5C62"
LINE = "#C8C8CC"
GREY = "#A4A4A8"
WIDTH = 10.8         # inches (1 poster column)

plt.rcParams.update(
    {
        "font.family": "cmr10",
        "font.size": 19,
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "white",
    }
)

TABLE1_FEATURES = [
    ("ball_dist_to_def_goal", "Ball dist. to goal (yd)"),
    ("dist_presser_to_ball", "Presser-to-ball dist. (yd)"),
    ("n_cover_goal_side", "Goal-side cover count"),
    ("local_num_adv_10m", "Local 10 yd num. adv."),
    ("frac_blocked_pass_lanes", "Blocked pass-lane frac."),
]


def print_table1_stats(df: pd.DataFrame) -> None:
    print("=" * 82)
    print(f"POSTER TABLE 1 SUMMARY STATISTICS (n = {len(df):,} outfield engagements)")
    print("=" * 82)
    print(f"  {'Feature':<28} {'Mean':>8} {'SD':>8} {'Min':>8} {'Max':>8} {'Missing':>9}")
    print(f"  {'-'*28} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*9}")
    for col, label in TABLE1_FEATURES:
        s = df[col]
        miss_pct = float(s.isna().mean() * 100.0)
        print(
            f"  {label:<28} {s.mean():>8.2f} {s.std():>8.2f} "
            f"{s.min():>8.2f} {s.max():>8.2f} {miss_pct:>8.1f}%"
        )


def make_eda_pitch_map(df: pd.DataFrame, preview_dir: Path | None = None) -> Path:
    """Attacking-right pitch map of Hold (teal) vs. Commit (rust orange) engagements."""
    rng = np.random.default_rng(42)
    hold_df = df[df["action"] == 0]
    comm_df = df[df["action"] == 1]

    # Clean stratified subsample so vector PDF stays lightweight (< 200 KB) for Overleaf
    hold_s = hold_df.sample(n=1400, random_state=42)
    comm_s = comm_df.sample(n=600, random_state=42)

    fig = plt.figure(figsize=(WIDTH, 5.45))
    ax = fig.add_axes([0.01, 0.11, 0.98, 0.82])
    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="white",
        line_color=GREY,
        linewidth=1.8,
        goal_type="box",
    )
    pitch.draw(ax=ax)

    # Subtle vertical zone dividers at y=18 and y=62 (wide vs central/half-space)
    ax.axhline(18.0, color=LINE, linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(62.0, color=LINE, linestyle="--", linewidth=1.2, zorder=1)

    ax.scatter(
        hold_s["ball_x"], hold_s["ball_y"],
        s=32, color=ACCENT, alpha=0.32, lw=0, zorder=2,
        label=f"Hold ({len(hold_df):,} total; 82.4%)",
    )
    ax.scatter(
        comm_s["ball_x"], comm_s["ball_y"],
        s=52, color=SECOND, alpha=0.68, ec="white", lw=0.6, zorder=3,
        label=f"Commit ({len(comm_df):,} total; 17.6%)",
    )

    # Attack direction arrow & defended goal label (clean white pill, no ASCII > in cmr10)
    ax.annotate(
        "", xy=(40, 7.0), xytext=(10, 7.0),
        arrowprops=dict(arrowstyle="->", color=INK, lw=2.0), zorder=5,
    )
    ax.text(
        25, 13.5, "Attack direction (defended goal right)", ha="center", va="center",
        fontsize=14.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=LINE, lw=0.9, alpha=0.94), zorder=6,
    )

    # Empirical Commit% by pitch third (defensive third x>=80 vs midfield/high)
    def_third_c = df.loc[df["ball_x"] >= 80, "action"].mean() * 100
    mid_third_c = df.loc[(df["ball_x"] >= 40) & (df["ball_x"] < 80), "action"].mean() * 100
    high_third_c = df.loc[df["ball_x"] < 40, "action"].mean() * 100

    ax.text(20, 72.5, f"High press: {high_third_c:.1f}%", ha="center", va="center", fontsize=15, color=SOFT,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LINE, lw=1.0, alpha=0.92), zorder=6)
    ax.text(60, 72.5, f"Midfield: {mid_third_c:.1f}%", ha="center", va="center", fontsize=15, color=SOFT,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LINE, lw=1.0, alpha=0.92), zorder=6)
    ax.text(100, 72.5, f"Def. third: {def_third_c:.1f}%", ha="center", va="center", fontsize=15, color=SECOND,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=SECOND, lw=1.2, alpha=0.95), zorder=6)

    ax.set_title("Commit vs. Hold engagements (subsampled n = 2,000)", loc="center", fontsize=18.5, pad=8)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2,
        frameon=False, handletextpad=0.3, columnspacing=1.5, fontsize=17.5,
    )

    out_pdf = OUT_DIR / "eda_pitch_map.pdf"
    fig.savefig(out_pdf)
    if preview_dir is not None:
        fig.savefig(preview_dir / "eda_pitch_map.png", dpi=180)
    plt.close(fig)
    return out_pdf


def make_eda_cover_outcome(df: pd.DataFrame, preview_dir: Path | None = None) -> Path:
    """Two-panel poster-native EDA chart: Goal-Side Cover & Local 10 yd Superiority vs Commit% & delta_epv."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 4.15))
    fig.subplots_adjust(left=0.075, right=0.935, bottom=0.23, top=0.80, wspace=0.34)

    # Panel A: Goal-side cover (0, 1, 2+)
    cov_masks = [
        ("0\n(isol.)", df["n_cover_goal_side"] == 0),
        ("1\ncover", df["n_cover_goal_side"] == 1),
        ("2+\ncover", df["n_cover_goal_side"] >= 2),
    ]
    c_labels = [m[0] for m in cov_masks]
    c_rates = [df.loc[m[1], "action"].mean() * 100.0 for m in cov_masks]
    c_epvs = [df.loc[m[1], "delta_epv_6s"].mean() * 1000.0 for m in cov_masks]

    x1 = np.arange(3)
    ax1.bar(x1, c_rates, width=0.46, color=ACCENT, zorder=2, label="Commit %")
    for i, r in enumerate(c_rates):
        ax1.text(i, r + 0.8, f"{r:.1f}%", ha="center", va="bottom", fontsize=16.5, color=ACCENT)
    ax1.set_xticks(x1, c_labels, color=SOFT, fontsize=16.5)
    ax1.set_yticks([0, 10, 20, 30], ["0", "10", "20", "30"], color=SOFT, fontsize=16)
    ax1.set_ylim(0, 31)
    ax1.set_ylabel("Commit rate (%)", fontsize=17, color=ACCENT)
    ax1.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    ax1.tick_params(length=0, pad=5)
    for side in ("top", "left"):
        ax1.spines[side].set_visible(False)
    ax1.spines["bottom"].set(color=LINE, lw=1.3)

    ax1_r = ax1.twinx()
    ax1_r.plot(x1, c_epvs, color=SECOND, marker="o", ms=9, lw=2.4, zorder=4, label="Mean dEPV")
    for i, v in enumerate(c_epvs):
        ax1_r.text(
            i, v + 0.55, f"+{v:.1f}", ha="center", va="bottom", fontsize=15, color=SECOND,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=5,
        )
    ax1_r.set_ylim(0, 9.2)
    ax1_r.set_yticks([0, 3, 6, 9], ["0", "3", "6", "9"], color=SECOND, fontsize=15)
    ax1_r.tick_params(length=0, pad=4)
    for side in ("top", "left", "bottom", "right"):
        ax1_r.spines[side].set_visible(False)
    ax1.set_title("By goal-side cover count", loc="left", fontsize=18.5, pad=10)

    # Panel B: Local 10 yd numerical superiority (< 0, 0, >= +1)
    loc_masks = [
        ("Outnum.\n($< 0$)", df["local_num_adv_10m"] < 0),
        ("Even\n($0$)", df["local_num_adv_10m"] == 0),
        ("Superior\n($\\geq +1$)", df["local_num_adv_10m"] >= 1),
    ]
    l_labels = [m[0] for m in loc_masks]
    l_rates = [df.loc[m[1], "action"].mean() * 100.0 for m in loc_masks]
    l_epvs = [df.loc[m[1], "delta_epv_6s"].mean() * 1000.0 for m in loc_masks]

    x2 = np.arange(3)
    ax2.bar(x2, l_rates, width=0.46, color=ACCENT, zorder=2)
    for i, r in enumerate(l_rates):
        ax2.text(i, r + 0.8, f"{r:.1f}%", ha="center", va="bottom", fontsize=16.5, color=ACCENT)
    ax2.set_xticks(x2, l_labels, color=SOFT, fontsize=16.5)
    ax2.set_yticks([0, 10, 20, 30], ["0", "10", "20", "30"], color=SOFT, fontsize=16)
    ax2.set_ylim(0, 31)
    ax2.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    ax2.tick_params(length=0, pad=5)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["bottom"].set(color=LINE, lw=1.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, l_epvs, color=SECOND, marker="o", ms=9, lw=2.4, zorder=4)
    for i, v in enumerate(l_epvs):
        ax2_r.text(
            i, v + 0.55, f"+{v:.1f}", ha="center", va="bottom", fontsize=15, color=SECOND,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=5,
        )
    ax2_r.set_ylim(0, 9.2)
    ax2_r.set_yticks([0, 3, 6, 9], ["0", "3", "6", "9"], color=SECOND, fontsize=15)
    ax2_r.set_ylabel(r"Mean $\Delta\mathrm{EPV}_{6\mathrm{s}}$ ($\times 10^{-3}$)", fontsize=16.5, color=SECOND, labelpad=6)
    ax2_r.tick_params(length=0, pad=4)
    for side in ("top", "left", "bottom", "right"):
        ax2_r.spines[side].set_visible(False)
    ax2.set_title("By local 10 yd numerical advantage", loc="left", fontsize=18.5, pad=10)

    # Shared compact legend at top
    h1, _ = ax1.get_legend_handles_labels()
    h2, _ = ax1_r.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        ["Empirical Commit rate (%)", r"Mean $\Delta\mathrm{EPV}_{6\mathrm{s}}$ ($\times 10^{-3}$, lower = better defense)"],
        loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, fontsize=15.5,
    )

    out_pdf = OUT_DIR / "eda_cover_outcome.pdf"
    fig.savefig(out_pdf)
    if preview_dir is not None:
        fig.savefig(preview_dir / "eda_cover_outcome.png", dpi=180)
    plt.close(fig)
    return out_pdf


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_PARQUET)
    print_table1_stats(df)

    # Save temporary PNG previews in artifact scratch dir for visual check (never inside repo)
    scratch_dir = Path(r"C:\Users\USER\.gemini\antigravity\brain\50096986-7051-4e80-bb50-8c474216f123\scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    p1 = make_eda_pitch_map(df, scratch_dir)
    p2 = make_eda_cover_outcome(df, scratch_dir)

    print("\n--- Poster Vector PDF Verification ---")
    for p in (p1, p2):
        kb = p.stat().st_size / 1024.0
        print(f"  {p.as_posix():<40} | {kb:6.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
