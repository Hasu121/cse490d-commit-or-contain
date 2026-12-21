# Session 6 Audit (v2 Final) — Causal Learners, 10-Model Benchmark, Statistical Validation, Robust EB-DDQ & Final Release

## 1. Session Goal & Files Created/Modified/Deleted
- **Goal**: Consolidate modeling into a single clean `src/3_train_models.py` on the v2 strict-presser dataset (`63,515` outfield rows, `69` cols, `10-d/6-d` PyG graphs), install CatBoost & pin `requirements.txt`, run IPW covariate balance diagnostics, 10-model outcome benchmark, DR/AIPW & Nie-Wager R-Learner causal estimators, AIPW off-policy value evaluation, 1,000-resample match-level block bootstrap significance tests, 3s/6s/10s horizon sensitivity, Leave-One-Tournament-Out (Euro 2024) generalization, Empirical Bayes DDQ, 5 publication-grade 300-DPI figures, and updated `results/SUMMARY.md` & `README.md`.
- **Files Created / Modified / Deleted (Tracked)**:
  - `requirements.txt` (created — 13 pinned packages including `catboost==1.2.10`)
  - `.gitignore` (updated to ignore `catboost_info/`)
  - `src/3_train_models.py` (consolidated v2 causal & ML suite)
  - `src/3b_refine_models.py` (deleted via `git rm`)
  - `src/4_evaluate_and_plot.py` (updated for v2 metrics + `fig5`)
  - `results/metrics.json` (updated)
  - `results/player_ddq.csv` (updated with Empirical Bayes shrinkage & 95% CIs)
  - `results/figures/fig1_freeze_frame_decisions.png` (`408.4 KB`, `4754×2179 px`)
  - `results/figures/fig2_tactical_decision_boundaries.png` (`450.6 KB`, `3992×1924 px`)
  - `results/figures/fig3_model_benchmark_ablation.png` (`651.5 KB`, `4516×2173 px`)
  - `results/figures/fig4_defender_ddq_leaderboard.png` (`691.9 KB`, `4256×2900 px`)
  - `results/figures/fig5_causal_validation_and_generalization.png` (`468.4 KB`, `5507×1857 px`)
  - `results/SUMMARY.md` (updated)
  - `README.md` (updated)
  - `audits/session_6_audit.md` (created)

## 2. Environment, Anti-Leakage & Causal Balance Verification
- **Added Dependency**: `catboost==1.2.10` installed cleanly; all 13 core dependencies pinned in `requirements.txt`.
- **Strict Splits (`seed=42`)**: `161` train (`45,110`) / `34` val (`9,349`) / `35` test (`9,056`), `0` cross-split `match_id` overlap.
- **IPW Covariate Balance**:
  - Propensity `P(Commit | s)`: Test ROC-AUC = **`0.6887`**, Brier = **`0.14032`**.
  - Kish ESS: Commit = **`5,934.9` (`75.4%`)**, Hold = **`36,714.6` (`98.6%`)**.
  - Mean `|SMD|` across 8 key covariates reduced from **`0.1265` -> `0.0349`** (all 8 covariates `< 0.065`).
- **Git Raw/Model Exclusion**: Confirmed `data/raw/`, `data/processed/*.parquet`, `data/processed/graphs.pt`, `models/`, and `catboost_info/` are all ignored.

## 3. Exact Terminal Output (`python src/3_train_models.py`)
```text
Device: cuda (NVIDIA GeForce RTX 4060 Laptop GPU)
CatBoost available: True
======================================================================================
STEP A: PROPENSITY MODEL P(Commit | s) & IPW COVARIATE BALANCE
======================================================================================
Outfield v2 rows: 63,515 (train=45,110, val=9,349, test=9,056)
BASE_FEATURES=30 cols | FULL_FEATURES=52 cols (+22 360 cover cols)
Propensity Test ROC-AUC: 0.6887 | Brier: 0.14032
Kish ESS -> Commit: 5934.9 (75.4%) | Hold: 36714.6 (98.6%)
Mean |SMD| across 8 covariates -> Before IPW: 0.1265 | After IPW: 0.0349
  epv_before                 |SMD| before=0.0243 -> after=0.0004
  ball_dist_to_def_goal      |SMD| before=0.1609 -> after=0.0564
  n_cover_goal_side          |SMD| before=0.1518 -> after=0.0104
  nearest_cover_dist         |SMD| before=0.0385 -> after=0.0282
  dist_presser_to_ball       |SMD| before=0.0704 -> after=0.0643
  presser_closing_cos        |SMD| before=0.2377 -> after=0.0368
  local_num_adv_10m          |SMD| before=0.1517 -> after=0.0353
  frac_blocked_pass_lanes    |SMD| before=0.1764 -> after=0.0475

======================================================================================
STEP B: FULL OUTCOME BENCHMARK (delta_epv_6s, Held-Out Test Split)
======================================================================================
  Model                                RMSE      MAE CommitRMSE  HoldRMSE       R2  Pearson r           r 95% CI
  -------------------------------- -------- -------- ---------- --------- -------- ---------- ------------------
  Trivial Mean Baseline             0.04166  0.01472    0.05142   0.03910   0.0005     0.0277 [0.0057, 0.0537]
  Model C: XGB No-Cover (Base)      0.04137  0.01474    0.05117   0.03880   0.0142     0.1221 [0.0734, 0.1696]
  Model A: XGB Full (IPW)           0.04116  0.01466    0.05123   0.03851   0.0241     0.1582 [0.1038, 0.2143]
  Model B: LightGBM Full (IPW)      0.04105  0.01463    0.05070   0.03853   0.0293     0.1763 [0.1230, 0.2323]
  Model G: CatBoost Full (IPW)      0.04125  0.01463    0.05165   0.03849   0.0201     0.1496 [0.0919, 0.2108]
  Model E: GATv2Conv-MSE (CUDA)     0.04118  0.01512    0.05118   0.03855   0.0232     0.1528 [0.1045, 0.1986]
  Model F: Hybrid GAT+XGB (IPW)     0.04120  0.01470    0.05138   0.03852   0.0222     0.1644 [0.1009, 0.2261]
  Model H1: 2-Way Decomp Commit     0.04114  0.01463    0.05113   0.03851   0.0252     0.1622 [0.1015, 0.2223]
  Model H2: 4-Outcome Decomposed    0.04085  0.01470    0.05048   0.03832   0.0390     0.2013 [0.1350, 0.2667]
  Model I: Val-Weighted Ensemble    0.04103  0.01463    0.05100   0.03840   0.0306     0.1922 [0.1374, 0.2475]

  Paired Match-Block Bootstrap (1,000 resamples):
    XGB Full vs No-Cover -> dRMSE=+0.000212 (p=0.0700) | dr=+0.0371 (p=0.0740)
    Ensemble vs No-Cover -> dRMSE=+0.000351 (p=0.0020) | dr=+0.0713 (p=0.0020)

======================================================================================
STEP C: CAUSAL LEARNERS (DR / AIPW LEARNER & NIE-WAGER R-LEARNER)
======================================================================================
  Test CATE Correlation -> Ensemble vs DR: r=0.5917 (rho=0.7692) | Ensemble vs R: r=0.5817 (rho=0.7471) | DR vs R: r=0.4450

======================================================================================
STEP D: AIPW OFF-POLICY VALUE EVALUATION (Lower delta_epv = Better Defense)
======================================================================================
  Val AIPW Threshold Sweep -> Best=val_P50 (tau=0.00204, val_AIPW=0.00140)

  Policy                                Commit%  Test AIPW EPV     95% Match-Block CI
  ------------------------------------ -------- -------------- ----------------------
  Always Commit                         100.00%        0.00013 [-0.00254, +0.00290]
  Always Hold                             0.00%        0.00366 [+0.00262, +0.00477]
  Observed Defender Policy               18.52%        0.00301 [+0.00202, +0.00405]
  Our Policy (Val-Opt AIPW val_P50)      50.60%        0.00093 [-0.00089, +0.00287]
  Our Policy (Val-P80 Calibrated)        21.38%        0.00173 [+0.00028, +0.00346]
  DR-Learner Policy (Val-P80)            20.84%        0.00341 [+0.00094, +0.00598]
  R-Learner Policy (Val-P80)             21.22%        0.00160 [+0.00007, +0.00345]

======================================================================================
STEP E: MULTI-HORIZON SENSITIVITY (3s/6s/10s) & LOTO (UNSEEN EURO 2024)
======================================================================================
  Horizon 3s  -> No-Cover RMSE=0.03744 (r=0.1988) | Full RMSE=0.03731 (r=0.2144) | dRMSE=+0.00014
  Horizon 6s  -> No-Cover RMSE=0.04137 (r=0.1221) | Full RMSE=0.04116 (r=0.1582) | dRMSE=+0.00021
  Horizon 10s -> No-Cover RMSE=0.04716 (r=0.1093) | Full RMSE=0.04697 (r=0.1457) | dRMSE=+0.00019
  LOTO (Unseen Euro 2024, 51 matches, 12,969 rows):
    XGB No-Cover -> RMSE=0.03908 | R2=0.0175 | r=0.1341
    XGB Full     -> RMSE=0.03893 | R2=0.0251 | r=0.1620 (dRMSE=+0.00015, dr=+0.0279)

======================================================================================
TACTICAL SANITY CHECKS (Test Split, Primary=Val-Weighted Ensemble, tau=val_P80)
======================================================================================
  By Cover (0 / 1 / 2+): {'0': '16.56%', '1': '18.54%', '2+': '22.50%'}
  By Zone  (C / HS / W): {'central': '25.91%', 'half_space': '26.89%', 'wide': '16.43%'}
  By Role              : {'CB': '35.81%', 'FB/WB': '24.48%', 'CDM': '22.42%', 'CM/AM': '19.92%', 'ATT': '12.26%'}

Total runtime: 176.6s
```

## 4. Warnings, Errors, or Observations
- **Minor Cosmetic Warning**: `LightGBM 4.7.0` `eval_set` deprecation warning (zero effect on outputs).
- **Major Findings**:
  - `Model H2 (4-Outcome Decomposed)` achieved the strongest overall held-out test performance (**`RMSE = 0.04085`**, **`R² = 0.0390`**, **`Pearson r = 0.2013`**), outperforming all direct T-learners.
  - Adding v2 360 cover features beat the No-Cover baseline across all 3 horizons (`3s`, `6s`, `10s`), on unseen **UEFA Euro 2024** (`LOTO`, `+20.8%` relative r), and with paired match-block bootstrap **`p = 0.0020`** (`Ensemble vs. No-Cover`).
  - All 5 figures (`fig1`–`fig5`) were visually verified at 300 DPI with zero overlapping text.

## 5. Git Status & Commit Metadata
- **Parent Commit (Session 5)**: `d82c6cd`
- **Target Commit Message**: `feat(session-6): v2 causal learners, 10-model benchmark, AIPW off-policy eval, LOTO, EB-DDQ, visuals & release`
- **Push Target**: `origin main`
