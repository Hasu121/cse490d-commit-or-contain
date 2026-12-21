# Commit or Contain? Counterfactual Valuation of Defensive Tackle-vs.-Hold Decisions with StatsBomb 360 Spatial Context

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-GATv2Conv-orange.svg)](https://pytorch-geometric.readthedocs.io/)
[![StatsBomb 360](https://img.shields.io/badge/Data-Hudl%20StatsBomb%20360-green.svg)](https://github.com/hudl/open-data)

## Overview
When an outfield defender closes down a ball-carrier on a `120 × 80 yd` pitch, they face a fundamental tactical trade-off: **Commit** (step in to tackle/challenge, risking getting dribbled past or conceding a foul) or **Hold / Contain** (jockey, delay progression, and wait for cover). Existing defensive valuation frameworks either assign retrospective credit to realized actions and preventative positioning using proprietary `25 Hz` optical tracking — such as **VAEP** (Decroos et al., KDD 2019), GNN-based **DEFCON** (Kim et al., MIT Sloan 2026, arXiv:2512.10355), and **exPress** (Lee et al., MIT Sloan 2025) — or evaluate collective spatial shape on open StatsBomb 360 freeze-frames without modeling the presser's discrete counterfactual tackle-vs.-hold choice (**Umemoto & Fujii**, Hudl StatsBomb Conference 2023; **Kakka**, Hudl Performance Insights 2026).

This project addresses that open-data gap across **63,515 outfield pressure engagements in 230 Hudl StatsBomb 360 matches** (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, and `UEFA Euro 2024`). Using **strict presser-specific action attribution**, a leak-free train-only `16 × 12` Expected Threat (xT) + shot xG target (`delta_epv_6s`, plus `3s`/`10s` horizons), and stabilized IPW covariate balancing (`mean |SMD|: 0.1265 -> 0.0349`), we benchmark **11 outcome models** (GBDTs, CatBoost, `GATv2Conv`, Hybrid GAT+XGB, 4-Outcome Decomposed, and Val-Weighted Ensemble) alongside dedicated causal learners (**DR/AIPW** & **Nie-Wager R-Learner**), a strict **2×2 Cover × Decomposition ablation**, **zero-leakage 4-tournament LOTO** holdouts, and **Empirical Bayes Defensive Decision Quality (EB-DDQ)**.

> **Coordinate Unit Note:** StatsBomb open-data pitch coordinates are measured in **yards (`120 × 80 yd`)**. All spatial thresholds in this project (`<= 25 yd` goal-side cover, `10 yd` / `15 yd` local numerical superiority, `2 yd` pass-lane corridor, `<= 40 yd` graph edges) operate in StatsBomb yards (legacy parquet column suffixes `_10m`, `_15m`, `_sqm` retain their identifiers for schema compatibility and store values in `yd` / `sq yd`).

---

## Repository Structure
```text
cse490d-commit-or-contain/
├── AGENTS.md                         # Anti-leakage, reproducibility, and audit rules
├── README.md                         # Project showcase & reproduction guide
├── requirements.txt                  # Exact pinned Python package versions
├── .gitignore                        # Excludes data/raw/, *.parquet, *.pt, models/*, LaTeX aux
├── .agents/skills/                   # Domain skills (data, modeling, viz, auditing)
├── audits/                           # Session 0–9 verbatim audit logs
├── poster/                           # Official BRACU CSE490D 48x24in LaTeX poster & Overleaf ZIP
│   ├── poster.tex
│   ├── researchposter.cls
│   ├── figures/                      # Vector cmr10 EDA PDFs (eda_pitch_map.pdf, eda_cover_outcome.pdf)
│   └── CSE490D_Commit_or_Contain_Poster_Overleaf.zip
├── src/
│   ├── 1_download_data.py            # Parallel StatsBomb 360 downloader & validator
│   ├── 2_build_dataset.py            # v2 splits, train-only xT, strict presser labels, features & PyG graphs
│   ├── 3_train_models.py             # Unified v2 causal & ML suite (10 models, DR/R-Learner, AIPW, EB-DDQ)
│   ├── 4_evaluate_and_plot.py        # 300-DPI publication figures generator (fig1–fig5)
│   ├── 5_final_validation.py         # Zero-leakage 4-tournament LOTO, LOGO ablation, DDQ stability & fig6
│   ├── 6_generate_poster_assets.py   # Poster vector EDA PDFs & Table 1 summary stats
│   └── 7_session9_fixes.py           # Clean 2x2 Cover x Decomposition ablation & paired match bootstrap
├── data/                             # [Git-ignored raw/processed binaries; reproducible via src/]
│   └── processed/splits.json         # Tracked deterministic 161/34/35 match split map (seed=42)
├── models/                           # [Git-ignored checkpoints; reproducible via src/3_train_models.py]
└── results/
    ├── SUMMARY.md                    # Report & presentation summary pack
    ├── metrics.json                  # Held-out test metrics, CIs, AIPW, horizon & tactical tables
    ├── final_validation_metrics.json # Session 7 4-tournament LOTO, LOGO, 5x5 DDQ stability & tipping points
    ├── session9_ablation_metrics.json# Session 9 2x2 Cover x Decomposition ablation & paired bootstrap p-values
    ├── player_ddq.csv                # 5-fold match-grouped OOF Empirical Bayes Defender DDQ leaderboard
    ├── manual_label_audit_sample.csv # 30 stratified match clips for manual footage cross-checking
    ├── xt_grid.npy                   # Train-only 16x12 Karun Singh xT grid
    ├── xt_grid_summary.json          # xT convergence & sanity statistics
    └── figures/                      # Publication-grade 300-DPI PNG figures (fig1–fig6)
```

---

## Teammate Quickstart (End-to-End Reproduction)
```bash
git clone https://github.com/Hasu121/cse490d-commit-or-contain.git
cd cse490d-commit-or-contain

# Install pinned dependencies (CUDA-enabled PyTorch recommended for GATv2Conv)
pip install -r requirements.txt

# 1. Download & validate 230 StatsBomb 360 matches (~2.36 GB into data/raw/statsbomb_360/)
python src/1_download_data.py

# 2. Build match-grouped splits, train-only 16x12 xT, strict presser labels, 69-col features & 63.5k PyG graphs
python src/2_build_dataset.py

# 3. Train 10-model benchmark, DR/R-Learner, exploratory AIPW eval, bootstrap CIs & EB-DDQ
python src/3_train_models.py

# 4. Run clean 2x2 Cover x Decomposition ablation & paired match-block bootstrap
python src/7_session9_fixes.py

# 5. Generate 300-DPI publication figures (fig1–fig5) and poster vector EDA PDFs
python src/4_evaluate_and_plot.py
python src/6_generate_poster_assets.py

# 6. (Optional) Re-run full 4-tournament zero-leakage LOTO, LOGO ablation, DDQ stability & fig6
python src/5_final_validation.py
```

---

## Held-Out Test-Set Benchmark & Clean 2×2 Ablation (`9,056` Rows, `35` Unseen Matches)

### 1. Clean 2×2 Cover × Decomposition Ablation (`results/session9_ablation_metrics.json`)
To separate the contribution of **multi-player 360 cover features** (`30` No-Cover cols vs. `52` Full cols) from **4-outcome decomposition** ($\sum_k P(k \mid s,a)\cdot E[\Delta\text{EPV} \mid s,a,k]$ with exact $\Delta\text{EPV} = -\text{EPV}_{\text{before}}$ on turnovers):

| Model | 360 Cover (22 cols) | 4-Outcome Decomp | Test RMSE | Test R² | Test Pearson r |
|---|:---:|:---:|---:|---:|---:|
| `XGB No-Cover` (30 cols) | No | No | `0.04137` | `0.0142` | `0.1221` |
| `XGB Full` (52 cols) | Yes | No | `0.04116` | `0.0241` | `0.1582` |
| `4-Outcome No-Cover` (30 cols) | No | Yes | `0.04107` | `0.0287` | `0.1717` |
| **`4-Outcome Full` (52 cols)** | **Yes** | **Yes** | **`0.04085`** | **`0.0390`** | **`0.2013`** |
| `Val-Weighted Ensemble` (reference) | Yes | Mix | `0.04103` | `0.0306` | `0.1922` |

**1,000-Resample Paired Match-Block Bootstrap (`35` test `match_id`s, `seed=42`, one-sided `p`):**
- **Isolated Cover Lift in GBDT (`XGB Full` vs. `XGB No-Cover`):** `dRMSE = +0.000208` (`p = 0.0700`), `dr = +0.0361` (`95% CI [-0.0117, +0.0895]`, `p = 0.0740`).
- **Isolated Cover Lift in 4-Outcome (`4-Outcome Full` vs. `4-Outcome No-Cover`):** `dRMSE = +0.000218` (`p = 0.0510`), `dr = +0.0296` (`95% CI [-0.0088, +0.0688]`, `p = 0.0660`).
- **Isolated Decomposition Lift (`4-Outcome` vs. `XGB`):** Without cover: `dRMSE = +0.000305` (**`p = 0.0420`**), `dr = +0.0497` (**`p = 0.0430`**); with cover: `dRMSE = +0.000316` (**`p = 0.0380`**), `dr = +0.0431` (`p = 0.0550`).
- **Combined Architecture + Cover Lift (*not* cover alone):** `Val-Weighted Ensemble` vs. `XGB No-Cover`: `dRMSE = +0.000345` (**`p = 0.0020`**), `dr = +0.0701` (**`p = 0.0020`**); `4-Outcome Full` vs. `XGB No-Cover`: `dRMSE = +0.000523` (**`p = 0.0020`**), `dr = +0.0793` (**`p = 0.0050`**).
- **LOGO Collinearity Finding:** In Session 7's 7-group Leave-One-Group-Out ablation, dropping the 6-column *Core Teammate Cover* group alone shifted `XGB Full` `r` from `0.1582 -> 0.1652` because raw cover counts overlap with *Local 10 yd/15 yd Superiority* (`dr = -0.0078` when dropped) and *Momentum & Closing* (`dr = -0.0095` when dropped).

### 2. Full 11-Model Held-Out Test Comparison

| Model | Overall RMSE | Overall MAE | Commit RMSE | Hold RMSE | R² | Pearson r (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Trivial Mean Baseline | `0.04166` | `0.01472` | `0.05142` | `0.03910` | `0.0005` | `0.0277` `[0.0057, 0.0537]` |
| Model C: XGB No-Cover (Base, 30 cols) | `0.04137` | `0.01474` | `0.05117` | `0.03880` | `0.0142` | `0.1221` `[0.0734, 0.1696]` |
| Model G: CatBoost Full (IPW, 52 cols) | `0.04125` | `0.01463` | `0.05165` | `0.03849` | `0.0201` | `0.1496` `[0.0919, 0.2108]` |
| Model E: GATv2Conv-MSE (10-d/6-d, CUDA) | `0.04118` | `0.01512` | `0.05118` | `0.03855` | `0.0232` | `0.1528` `[0.1045, 0.1986]` |
| Model A: XGB Full (IPW, 52 cols) | `0.04116` | `0.01466` | `0.05123` | `0.03851` | `0.0241` | `0.1582` `[0.1038, 0.2143]` |
| Model H1: 2-Way Decomp Commit | `0.04114` | `0.01463` | `0.05113` | `0.03851` | `0.0252` | `0.1622` `[0.1015, 0.2223]` |
| Model F: Hybrid GAT+XGB (IPW, 63 cols) | `0.04120` | `0.01470` | `0.05138` | `0.03852` | `0.0222` | `0.1644` `[0.1009, 0.2261]` |
| Model H2-Base: 4-Outcome No-Cover (30 cols) | `0.04107` | `0.01474` | **`0.05043`** | `0.03862` | `0.0287` | `0.1717` `[0.1016, 0.2355]` |
| Model B: LightGBM Full (IPW, 52 cols) | `0.04105` | **`0.01463`** | `0.05070` | `0.03853` | `0.0293` | `0.1763` `[0.1230, 0.2323]` |
| Model I: Val-Weighted Ensemble | `0.04103` | **`0.01463`** | `0.05100` | `0.03840` | `0.0306` | `0.1922` `[0.1374, 0.2475]` |
| **Model H2: 4-Outcome Full (52 cols)** | **`0.04085`** | `0.01470` | `0.05048` | **`0.03832`** | **`0.0390`** | **`0.2013`** `[0.1350, 0.2667]` |

- **Exploratory AIPW Off-Policy Note:** On held-out test matches, budget-matched `Val-P80` (`21.38%` commit) yields lower AIPW EPV (`+0.00173`) than Observed Defenders (`18.52%` commit, `+0.00301`) and Always Hold (`+0.00366`). However, unconstrained `Always Commit` scores `+0.00013` (`95% CI [-0.00254, +0.00290]`), reflecting unobserved `25 Hz` closing-speed and heavy-touch selection bias in static 360 snapshots; AIPW estimates are therefore presented strictly as **exploratory**, not as a proven `-42.5%` real-world threat reduction.

---

## Key Visuals

### 1. Counterfactual 360 Freeze-Frame Decisions (Commit vs. Contain)
![Freeze-Frame Decisions](results/figures/fig1_freeze_frame_decisions.png)

### 2. Tactical Decision Boundaries & Goal-Side Cover Effect
![Tactical Decision Boundaries](results/figures/fig2_tactical_decision_boundaries.png)

### 3. 11-Model Benchmark & Disentangled 2×2 Cover × Decomposition Ablation
![Model Benchmark and Ablation](results/figures/fig3_model_benchmark_ablation.png)

### 4. Empirical Bayes Defender Decision Quality (EB-DDQ) Leaderboard
![Defender DDQ Leaderboard](results/figures/fig4_defender_ddq_leaderboard.png)

### 5. IPW Covariate Balance (Love Plot), Exploratory AIPW Valuation & Horizon Robustness
![Causal Validation and Generalization](results/figures/fig5_causal_validation_and_generalization.png)

### 6. Zero-Leakage 4-Tournament LOTO & Confounding Tipping-Point Sensitivity
- **4/4 Unseen-Tournament Generalization (Fresh 3-Tournament xT Refitted Per Fold):** Monotonic ordering `XGB No-Cover < XGB Full < 4-Outcome Full` holds on every held-out tournament — `UEFA Euro 2020` (`r: 0.1028 -> 0.1320 -> 0.1577`), `FIFA World Cup 2022` (`0.1023 -> 0.1168 -> 0.1641`), `Women's World Cup 2023` (`0.1213 -> 0.1419 -> 0.1465`), and `UEFA Euro 2024` (`0.1141 -> 0.1501 -> 0.1573`).
- **DDQ Cross-Model Stability & Confounding Tipping Points:** Mean pairwise Spearman $\rho = 0.5515$ across 5 model families (`127` test defenders, `n >= 15`); exploratory `Val-P80` AIPW crosses Observed Defenders at added Commit penalty `delta* = 0.00599` (`14.36%` of `delta_epv_6s` SD).

![Final Scientific Validation](results/figures/fig6_scientific_validation.png)

---

## Data Attribution & References
- **Data Attribution:** All match events and 360 freeze-frames are sourced from **Hudl StatsBomb Open Data** (`https://github.com/hudl/open-data`). Please comply with Hudl StatsBomb's open-data license and credit Hudl StatsBomb when using or presenting these results.
- **References:**
  1. **Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019).** *Actions Speak Louder than Goals: Valuing Player Actions in Soccer*, Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining, pp. 1851–1861.
  2. **Kim, H., Seo, S., Choi, H., Boomstra, T., Yoon, J., & Park, C. (2026).** *Better Prevent than Tackle: Valuing Defense in Soccer Based on Graph Neural Networks*, MIT Sloan Sports Analytics Conference (arXiv:2512.10355).
  3. **Lee, M., Jo, G., Hong, M., Bauer, P., & Ko, S.-K. (2025).** *exPress: Contextual Valuation of Individual Players Within Pressing Situations in Soccer*, MIT Sloan Sports Analytics Conference.
  4. **Umemoto, R. & Fujii, K. (2023).** *Evaluation of Team Defense Positioning by Computing Counterfactuals Using StatsBomb 360 Data*, Hudl StatsBomb Conference.
  5. **Kakka, J. (2026).** *Beyond the First Defender in Football Pressing*, Hudl Performance Insights Conference.
  6. **Singh, K. (2019).** *Introducing Expected Threat (xT)*, Karun.in Football Analytics.
  7. **Nie, X. & Wager, S. (2021).** *Quasi-Oracle Estimation of Heterogeneous Treatment Effects*, Biometrika, 108(2), 299–319.
  8. **Brody, S., Alon, U., & Yahav, E. (2022).** *How Attentive are Graph Attention Networks? (GATv2)*, ICLR.
