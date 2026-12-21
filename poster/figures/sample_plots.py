"""Makes the two sample EDA plots on the CSE490D poster.

Run:  python sample_plots.py        (needs only numpy and matplotlib)
It writes shot_map.pdf and goals_by_distance.pdf next to this file.

To use your own data, replace simulate_shots() with a function that returns
three arrays. Coordinates follow StatsBomb: pitch 120 x 80, attack towards x = 120.
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Rectangle

logging.getLogger("fontTools").setLevel(logging.ERROR)
OUT = Path(__file__).resolve().parent
SIMULATED = True          # set to False once you plot real data

# Same colours and font as the poster
ACCENT, SECOND = "#006F94", "#C2500C"
INK, SOFT, LINE, GREY = "#18181C", "#5C5C62", "#C8C8CC", "#A4A4A8"
WIDTH = 10.8              # inches: one poster column, so font sizes print as set
plt.rcParams.update({
    "font.family": "cmr10",   # Computer Modern, ships with matplotlib
    "font.size": 20, "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
})


def simulate_shots(n=340, seed=10):
    """Returns x, y and goal (True/False) for n made-up shots."""
    rng = np.random.default_rng(seed)
    x = 120 - rng.gamma(3.4, 4.3, 3 * n)
    y = 40 + rng.normal(0, 4 + 0.42 * (120 - x))
    keep = (x > 88) & (x < 118.5) & (abs(y - 40) < 34)
    x, y = x[keep][:n], y[keep][:n]
    distance = np.hypot(120 - x, 40 - y)
    p_goal = 1 / (1 + np.exp(-(0.75 - 0.175 * distance)))
    return x, y, rng.random(n) < p_goal


def save(fig, name):
    if SIMULATED:
        fig.text(0.995, 0.012, "Simulated data", ha="right", va="bottom", fontsize=17, color=SOFT)
    fig.savefig(OUT / name)
    plt.close(fig)


def shot_map(x, y, goal):
    """Attacking end of the pitch, goal at the top."""
    fig = plt.figure(figsize=(WIDTH, 5.15))
    ax = fig.add_axes([0.005, 0.095, 0.99, 0.90])
    style = dict(fill=False, ec=GREY, lw=2)
    ax.add_patch(Rectangle((0, 84), 80, 36, **style))        # pitch
    ax.add_patch(Rectangle((18, 102), 44, 18, **style))      # penalty area
    ax.add_patch(Rectangle((30, 114), 20, 6, **style))       # six-yard box
    ax.add_patch(Rectangle((36, 120), 8, 1.8, **style))      # goal
    ax.add_patch(Arc((40, 108), 20, 20, theta1=217, theta2=323, ec=GREY, lw=2))
    ax.plot(40, 108, "o", color=GREY, ms=5)
    ax.scatter(y[~goal], x[~goal], s=95, color=GREY, alpha=0.65, lw=0, label=f"No goal ({(~goal).sum()})")
    ax.scatter(y[goal], x[goal], s=190, color=SECOND, ec="white", lw=1.6, label=f"Goal ({goal.sum()})", zorder=3)
    ax.set(xlim=(-0.4, 80.4), ylim=(86.5, 122.2), aspect="equal")
    ax.axis("off")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, -0.012), ncol=2,
               frameon=False, handletextpad=0.2, columnspacing=1.4, borderaxespad=0)
    save(fig, "shot_map.pdf")


def goals_by_distance(x, y, goal):
    """Share of shots that were scored, by distance to goal."""
    distance = np.hypot(120 - x, 40 - y)
    edges = [0, 6, 12, 18, 24, np.inf]
    names = ["under 6", "6 to 12", "12 to 18", "18 to 24", "over 24"]
    band = np.digitize(distance, edges) - 1
    count = np.array([(band == i).sum() for i in range(5)])
    rate = np.array([100 * goal[band == i].mean() if (band == i).any() else 0 for i in range(5)])

    fig = plt.figure(figsize=(WIDTH, 3.75))
    ax = fig.add_axes([0.085, 0.31, 0.905, 0.60])
    ax.bar(range(5), rate, width=0.46, color=ACCENT, zorder=2)
    for i, r in enumerate(rate):
        ax.text(i, r + 1.5, f"{r:.0f}%", ha="center", va="bottom")
    ax.set_xticks(range(5), [f"{n}\n{c} shots" for n, c in zip(names, count)], color=SOFT)
    ax.set_yticks([0, 20, 40, 60], ["0", "20", "40", "60"], color=SOFT)
    ax.set(ylim=(0, 72))
    ax.set_title("Shots scored (%), by distance to goal in yards", loc="left", fontsize=20, pad=8, x=-0.085)
    ax.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    ax.tick_params(length=0, pad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set(color=LINE, lw=1.3)
    save(fig, "goals_by_distance.pdf")


if __name__ == "__main__":
    shots = simulate_shots()
    shot_map(*shots)
    goals_by_distance(*shots)
