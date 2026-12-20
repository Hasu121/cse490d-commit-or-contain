# Commit or Contain? Counterfactual Valuation of Defensive 1v1 Decisions with Multi-Player 360 Context

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-GATv2Conv-orange.svg)](https://pytorch-geometric.readthedocs.io/)
[![StatsBomb 360](https://img.shields.io/badge/Data-Hudl%20StatsBomb%20360-green.svg)](https://github.com/hudl/open-data)

## Overview
When an outfield defender closes down a ball-carrier, they face a high-stakes tactical dilemma: **Commit** (step in to win the ball, risking getting dribbled past or conceding a foul) or **Hold / Contain** (jockey, delay progression, and wait for cover). Existing defensive valuation work either evaluates isolated 1v1 ball-carrier engagements without explicit multi-player off-ball cover graphs (e.g., **DEFCON**, MIT Sloan Sports Analytics Conference 2026) or focuses on off-ball pressing intensity rather than counterfactual action selection (**Umemoto & Fujii**, StatsBomb Conference 2023).

This project bridges that gap using **63,515 outfield pressure engagements across 230 StatsBomb 360 matches** (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, and `UEFA Euro 2024`). We combine a train-only 16×12 Expected Threat (xT) + shot xG possession-value target (`delta_epv`), stabilized Inverse Probability Weighting (IPW), a **Decomposed Commit Estimator**, two-head GBDT baselines with a strict **No-Cover Ablation**, and a two-head **PyTorch Geometric `GATv2Conv`** graph neural network over 360 freeze-frame player graphs to estimate counterfactual decision boundaries and **Defensive Decision Quality (DDQ)**.

---

## Repository Structure
```text
cse490d-commit-or-contain/
├── AGENTS.md                         # Anti-leakage, reproducibility, and audit rules
├── README.md                         # Project showcase & reproduction guide
├── .gitignore                        # Excludes data/raw/, *.parquet, *.pt, models/*
├── .agents/skills/                   # Domain skills (data, modeling, viz, auditing)
├── audits/                           # Session 0–4 verbatim audit logs
├── src/
│   ├── 1_download_data.py            # Parallel StatsBomb 360 downloader & validator
│   ├── 2_build_dataset.py            # Match-grouped splits, train-only xT, features & PyG graphs
│   ├── 3_train_models.py             # Initial Session 3 counterfactual modeling suite
│   ├── 3b_refine_models.py           # Final Session 3.5 suite (GAT-MSE, Hybrid, Decomposed, tau)
│   └── 4_evaluate_and_plot.py        # 300-DPI publication figures generator
├── data/                             # [Git-ignored raw/processed binaries; reproducible via src/]
│   └── processed/splits.json         # Tracked deterministic 161/34/35 match split map (seed=42)
├── models/                           # [Git-ignored checkpoints; reproducible via src/3b_refine_models.py]
└── results/
    ├── SUMMARY.md                    # Report & presentation summary pack
    ├── metrics.json                  # Exact held-out test metrics & tactical breakdowns
    ├── player_ddq.csv                # 5-fold match-grouped OOF Defender DDQ leaderboard
    ├── xt_grid.npy                   # Train-only 16x12 Karun Singh xT grid
    ├── xt_grid_summary.json          # xT convergence & sanity statistics
    └── figures/                      # Publication-grade 300-DPI PNG figures
```

---

## Teammate Quickstart (End-to-End Reproduction)
```bash
git clone https://github.com/Hasu121/cse490d-commit-or-contain.git
cd cse490d-commit-or-contain

# Install dependencies (PyTorch with CUDA recommended for GAT training)
pip install requests pandas numpy pyarrow scikit-learn xgboost lightgbm torch torch_geometric matplotlib mplsoccer

# 1. Download & validate 230 StatsBomb 360 matches (~2.36 GB into data/raw/statsbomb_360/)
python src/1_download_data.py

# 2. Build match-grouped splits, train-only 16x12 xT grid, tabular features & 63.5k PyG graphs
python src/2_build_dataset.py

# 3. Train Propensity/IPW, GBDTs, No-Cover Ablation, GAT-MSE, Hybrid GAT+XGB, Decomposed Commit & OOF DDQ
python src/3b_refine_models.py

# 4. Generate all four 300-DPI publication figures in results/figures/
python src/4_evaluate_and_plot.py
```

---

## Held-Out Test-Set Results (`9,056` Outfield Engagements, `35` Unseen Matches)

| Model | Overall RMSE | Overall MAE | Commit RMSE | Hold RMSE | R² | Pearson r |
|---|---:|---:|---:|---:|---:|---:|
| Trivial Mean Baseline | `0.04166` | `0.01471` | `0.05604` | `0.03702` | `0.0005` | `0.0278` |
| Model C: XGB No-Cover (Base, 23 cols) | `0.04130` | `0.01465` | `0.05592` | `0.03656` | `0.0177` | `0.1345` |
| Model B: LGBM Full (IPW, 34 cols) | `0.04130` | `0.01465` | `0.05574` | `0.03664` | `0.0175` | `0.1329` |
| Model E: GAT-MSE 360 (CUDA) | `0.04130` | `0.01546` | **`0.05534`** | `0.03679` | `0.0177` | `0.1369` |
| Model F: Hybrid GAT+XGB (IPW, 45 cols) | `0.04124` | `0.01464` | `0.05589` | **`0.03649`** | `0.0203` | `0.1451` |
| Model A: XGB Full (IPW, 34 cols) | `0.04123` | `0.01462` | `0.05578` | `0.03651` | `0.0210` | `0.1467` |
| **Decomposed Commit + XGB Hold** | **`0.04120`** | **`0.01458`** | `0.05568` | `0.03651` | **`0.0223`** | **`0.1513`** |

- **Propensity `P(Commit | s)`:** Test ROC-AUC = `0.6858` | Brier = `0.15239`
- **Commit-Success `P(commit_won | s)`:** Test ROC-AUC = `0.6033` | Brier = `0.21535`
- **360 Cover Ablation:** Adding 11 teammate-cover features improves Pearson r by **`+9.1%` relative** (`0.1345 -> 0.1467`) and R² by `+0.0033`.

---

## Key Visuals

### 1. Counterfactual 360 Freeze-Frame Decisions (Commit vs. Contain)
![Freeze-Frame Decisions](results/figures/fig1_freeze_frame_decisions.png)

### 2. Tactical Decision Boundaries & Goal-Side Cover Effect
![Tactical Decision Boundaries](results/figures/fig2_tactical_decision_boundaries.png)

### 3. Model Benchmark & 360 Cover-Feature Ablation
![Model Benchmark and Ablation](results/figures/fig3_model_benchmark_ablation.png)

### 4. Defender Decision Quality (DDQ) Leaderboard
![Defender DDQ Leaderboard](results/figures/fig4_defender_ddq_leaderboard.png)

---

## Data Attribution & References
- **Data Attribution:** All match events and 360 freeze-frames are sourced from **Hudl StatsBomb Open Data** (`https://github.com/hudl/open-data`). Please comply with Hudl StatsBomb's open-data license and credit Hudl StatsBomb when using or presenting these results.
- **References:**
  1. **DEFCON (2026).** *Quantifying 1v1 Defensive Decision-Making in Football*, MIT Sloan Sports Analytics Conference.
  2. **Umemoto, R. & Fujii, K. (2023).** *Evaluating Off-Ball Defensive Pressing with StatsBomb 360 Freeze-Frames*, StatsBomb Conference.
  3. **Singh, K. (2019).** *Introducing Expected Threat (xT)*, Karun.in Football Analytics.
  4. **Brody, S., Alon, U., & Yahav, E. (2022).** *How Attentive are Graph Attention Networks? (GATv2)*, ICLR.
