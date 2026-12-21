# Commit or Contain? Counterfactual Valuation of Defensive 1v1 Decisions with Multi-Player 360 Context

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-GATv2Conv-orange.svg)](https://pytorch-geometric.readthedocs.io/)
[![StatsBomb 360](https://img.shields.io/badge/Data-Hudl%20StatsBomb%20360-green.svg)](https://github.com/hudl/open-data)

## Overview
When an outfield defender closes down a ball-carrier, they face a high-stakes tactical dilemma: **Commit** (step in to win the ball, risking getting dribbled past or conceding a foul) or **Hold / Contain** (jockey, delay progression, and wait for cover). Existing defensive valuation work either evaluates isolated 1v1 ball-carrier engagements without explicit multi-player off-ball cover graphs (e.g., **DEFCON**, MIT Sloan Sports Analytics Conference 2026) or focuses on off-ball pressing intensity rather than counterfactual action selection (**Umemoto & Fujii**, StatsBomb Conference 2023).

This project bridges that gap using **63,515 outfield pressure engagements across 230 StatsBomb 360 matches** (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, and `UEFA Euro 2024`) with **strict presser-specific action attribution**, a train-only 16×12 Expected Threat (xT) + shot xG possession-value target (`delta_epv_6s`, plus `3s`/`10s` robustness horizons), stabilized IPW covariate balancing (`mean |SMD|: 0.1265 -> 0.0349`), a **10-model benchmark** (GBDTs, CatBoost, `GATv2Conv`, Hybrid GAT+XGB, 4-Outcome Decomposed, and Val-Weighted Ensemble), dedicated causal learners (**DR/AIPW** & **Nie-Wager R-Learner**), **AIPW off-policy value evaluation**, **Leave-One-Tournament-Out** validation on unseen UEFA Euro 2024, and **Empirical Bayes Defensive Decision Quality (EB-DDQ)**.

---

## Repository Structure
```text
cse490d-commit-or-contain/
├── AGENTS.md                         # Anti-leakage, reproducibility, and audit rules
├── README.md                         # Project showcase & reproduction guide
├── requirements.txt                  # Exact pinned Python package versions
├── .gitignore                        # Excludes data/raw/, *.parquet, *.pt, models/*
├── .agents/skills/                   # Domain skills (data, modeling, viz, auditing)
├── audits/                           # Session 0–6 verbatim audit logs
├── src/
│   ├── 1_download_data.py            # Parallel StatsBomb 360 downloader & validator
│   ├── 2_build_dataset.py            # v2 splits, train-only xT, strict presser labels, features & PyG graphs
│   ├── 3_train_models.py             # Unified v2 causal & ML suite (10 models, DR/R-Learner, AIPW, LOTO, EB-DDQ)
│   └── 4_evaluate_and_plot.py        # 300-DPI publication figures generator (5 figures)
├── data/                             # [Git-ignored raw/processed binaries; reproducible via src/]
│   └── processed/splits.json         # Tracked deterministic 161/34/35 match split map (seed=42)
├── models/                           # [Git-ignored checkpoints; reproducible via src/3_train_models.py]
└── results/
    ├── SUMMARY.md                    # Copy-pasteable report & presentation summary pack
    ├── metrics.json                  # Exact held-out test metrics, CIs, AIPW, LOTO & tactical tables
    ├── player_ddq.csv                # 5-fold match-grouped OOF Empirical Bayes Defender DDQ leaderboard
    ├── xt_grid.npy                   # Train-only 16x12 Karun Singh xT grid
    ├── xt_grid_summary.json          # xT convergence & sanity statistics
    └── figures/                      # Publication-grade 300-DPI PNG figures (fig1–fig5)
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

# 3. Train full 10-model benchmark, DR/R-Learner, AIPW off-policy eval, bootstrap CIs, LOTO & EB-DDQ
python src/3_train_models.py

# 4. Generate all five 300-DPI publication figures in results/figures/
python src/4_evaluate_and_plot.py
```

---

## Held-Out Test-Set Results (`9,056` Outfield Engagements, `35` Unseen Matches)

| Model | Overall RMSE | Overall MAE | Commit RMSE | Hold RMSE | R² | Pearson r (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Trivial Mean Baseline | `0.04166` | `0.01472` | `0.05142` | `0.03910` | `0.0005` | `0.0277` `[0.0057, 0.0537]` |
| Model C: XGB No-Cover (Base, 30 cols) | `0.04137` | `0.01474` | `0.05117` | `0.03880` | `0.0142` | `0.1221` `[0.0734, 0.1696]` |
| Model G: CatBoost Full (IPW, 52 cols) | `0.04125` | `0.01463` | `0.05165` | `0.03849` | `0.0201` | `0.1496` `[0.0919, 0.2108]` |
| Model E: GATv2Conv-MSE (10-d/6-d, CUDA) | `0.04118` | `0.01512` | `0.05118` | `0.03855` | `0.0232` | `0.1528` `[0.1045, 0.1986]` |
| Model A: XGB Full (IPW, 52 cols) | `0.04116` | `0.01466` | `0.05123` | `0.03851` | `0.0241` | `0.1582` `[0.1038, 0.2143]` |
| Model H1: 2-Way Decomp Commit | `0.04114` | `0.01463` | `0.05113` | `0.03851` | `0.0252` | `0.1622` `[0.1015, 0.2223]` |
| Model F: Hybrid GAT+XGB (IPW, 63 cols) | `0.04120` | `0.01470` | `0.05138` | `0.03852` | `0.0222` | `0.1644` `[0.1009, 0.2261]` |
| Model B: LightGBM Full (IPW, 52 cols) | `0.04105` | **`0.01463`** | `0.05070` | `0.03853` | `0.0293` | `0.1763` `[0.1230, 0.2323]` |
| Model I: Val-Weighted Ensemble | `0.04103` | **`0.01463`** | `0.05100` | `0.03840` | `0.0306` | `0.1922` `[0.1374, 0.2475]` |
| **Model H2: 4-Outcome Decomposed** | **`0.04085`** | `0.01470` | **`0.05048`** | **`0.03832`** | **`0.0390`** | **`0.2013`** `[0.1350, 0.2667]` |

- **Statistical Significance (1,000-resample Match-Block Bootstrap):** `Ensemble vs. No-Cover` **`p = 0.0020`** (`dRMSE = +0.000351`, `dr = +0.0713`).
- **AIPW Off-Policy Value:** At a matched commit rate (~`21%` vs. `18.5%` observed), our calibrated policy reduces expected EPV conceded from `+0.00301` to **`+0.00173` (`-42.5%`)**, and the Nie-Wager R-Learner policy reaches **`+0.00160` (`-46.8%`)**.
- **Unseen-Tournament Generalization (LOTO UEFA Euro 2024, 51 matches):** `XGB Full` beats `XGB No-Cover` (`r: 0.1341 -> 0.1620`, **`+20.8%` relative**).

---

## Key Visuals

### 1. Counterfactual 360 Freeze-Frame Decisions (Commit vs. Contain)
![Freeze-Frame Decisions](results/figures/fig1_freeze_frame_decisions.png)

### 2. Tactical Decision Boundaries & Goal-Side Cover Effect
![Tactical Decision Boundaries](results/figures/fig2_tactical_decision_boundaries.png)

### 3. v2 10-Model Benchmark & 360 Cover-Feature Ablation
![Model Benchmark and Ablation](results/figures/fig3_model_benchmark_ablation.png)

### 4. Empirical Bayes Defender Decision Quality (EB-DDQ) Leaderboard
![Defender DDQ Leaderboard](results/figures/fig4_defender_ddq_leaderboard.png)

### 5. Causal Validity (IPW Love Plot), AIPW Off-Policy Value & Generalization
![Causal Validation and Generalization](results/figures/fig5_causal_validation_and_generalization.png)

### 6. Session 7: Final Scientific Validation (Zero-Leakage 4-Tournament LOTO & Confounding Stress Test)
- **4/4 Unseen-Tournament Generalization (Fresh 3-Tournament xT Refitted Per Fold):** `4-Outcome Decomposed` outperforms `XGB No-Cover` on every single held-out tournament — `UEFA Euro 2020` (`+53.4%` rel. r), `FIFA World Cup 2022` (`+60.3%`), `Women's World Cup 2023` (`+20.7%`), and `UEFA Euro 2024` (`+37.9%`).
- **DDQ Cross-Model Stability & Confounding Robustness:** Mean pairwise Spearman $\rho = 0.5515$ across 5 distinct model families (`127` test defenders); AIPW off-policy advantage over Observed Defenders persists up to **`delta* = 0.00599` (`14.36%` of `delta_epv` SD)** under conservative hidden confounding (`0.00903` / `21.68%` SD vs. Always Hold).
- **Reproducible Validation & Manual Audit:** Run `python src/5_final_validation.py` to reproduce all Session 7 checks and `results/manual_label_audit_sample.csv` (`30` stratified match clips).

![Final Scientific Validation](results/figures/fig6_scientific_validation.png)

---

## Data Attribution & References
- **Data Attribution:** All match events and 360 freeze-frames are sourced from **Hudl StatsBomb Open Data** (`https://github.com/hudl/open-data`). Please comply with Hudl StatsBomb's open-data license and credit Hudl StatsBomb when using or presenting these results.
- **References:**
  1. **DEFCON (2026).** *Quantifying 1v1 Defensive Decision-Making in Football*, MIT Sloan Sports Analytics Conference.
  2. **Umemoto, R. & Fujii, K. (2023).** *Evaluating Off-Ball Defensive Pressing with StatsBomb 360 Freeze-Frames*, StatsBomb Conference.
  3. **Singh, K. (2019).** *Introducing Expected Threat (xT)*, Karun.in Football Analytics.
  4. **Nie, X. & Wager, S. (2021).** *Quasi-Oracle Estimation of Heterogeneous Treatment Effects (R-Learner)*, Biometrika.
  5. **Brody, S., Alon, U., & Yahav, E. (2022).** *How Attentive are Graph Attention Networks? (GATv2)*, ICLR.
