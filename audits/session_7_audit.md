# Session 7 Audit — Final Scientific Validation, Zero-Leakage 4-Tournament LOTO, LOGO Ablation, DDQ Stability & Confounding Sensitivity

## 1. Session Goal & Files Created/Modified
- **Goal**: Build and run `src/5_final_validation.py` as a clean, read-only scientific validation script (`seed=42`, without modifying `src/1–3`) to verify:
  1. Zero-leakage 4-tournament Leave-One-Tournament-Out (LOTO) generalization with a fresh 16×12 Karun Singh xT grid refitted strictly on the 3 training tournaments per fold.
  2. Top-15 XGBoost Gain & Test Permutation Importance (`n_repeats=5`) plus 7-group Leave-One-Group-Out (LOGO) feature ablation.
  3. 5×5 DDQ ranking stability (Spearman $\rho$ & Kendall $\tau$) across 5 distinct model architectures.
  4. Unobserved confounding sensitivity analysis (tipping-point stress test on AIPW off-policy value).
  5. Export of 30 stratified match clips to `results/manual_label_audit_sample.csv` for teammate footage cross-checking.
- **Files Created / Modified (Tracked)**:
  - `src/5_final_validation.py` (created)
  - `results/final_validation_metrics.json` (created)
  - `results/manual_label_audit_sample.csv` (created, `30` stratified rows)
  - `results/figures/fig6_scientific_validation.png` (created, `538.1 KB`, `4920×1916 px`, visually verified)
  - `results/SUMMARY.md` (updated with Section 7)
  - `README.md` (updated with Section 6 & `fig6` preview)
  - `audits/session_7_audit.md` (created)
- **Scope Verification**: `src/1_download_data.py`, `src/2_build_dataset.py`, `src/3_train_models.py`, and `src/4_evaluate_and_plot.py` were NOT modified.

## 2. Anti-Leakage & Verification Checks
- **Zero-Leakage LOTO xT Refitting**: For each held-out tournament $T \in \{\text{Euro 2020}, \text{WC 2022}, \text{WWC 2023}, \text{Euro 2024}\}$, `src/5_final_validation.py` verified `0` match overlap between the 3 training tournaments and $T$, refitted a fresh 16×12 xT grid strictly from raw events of the 3 training tournaments, recomputed `epv_before` and `delta_epv_6s` from that fold's xT grid, and refitted propensity IPW strictly on the 3 training tournaments.
- **Visual Verification**: `results/figures/fig6_scientific_validation.png` inspected directly at 300 DPI (`538.1 KB`, `4920×1916 px`) — clean layout with zero overlapping text.
- **Git Raw/Model Exclusion**: Confirmed `data/raw/`, `data/processed/*.parquet`, `data/processed/graphs.pt`, `models/`, and `catboost_info/` remain ignored.

## 3. Exact Terminal Output (`python src/5_final_validation.py`)
```text
Extracting per-match xT sufficient stats and exact 6s outcome coordinates from raw JSONs...
Extracted stats for 230 matches & 63,515 engagements in 9.9s.

============================================================================================
1. ZERO-LEAKAGE 4-TOURNAMENT LOTO (FRESH 3-TOURNAMENT xT GRID REFIT PER FOLD)
============================================================================================
  Held-Out Tournament      Matches    Rows |  No-Cover RMSE / r |  XGB Full RMSE / r | 4-Outcome RMSE / r | 4-Out r Lift
  ------------------------ ------- --------+--------------------+--------------------+--------------------+-------------
  UEFA Euro 2020                51  13,990 | 0.04131 / 0.1028 | 0.04116 / 0.1320 | 0.04102 / 0.1577 |       +53.4%
  FIFA World Cup 2022           64  14,493 | 0.03788 / 0.1023 | 0.03777 / 0.1168 | 0.03753 / 0.1641 |       +60.3%
  Women's World Cup 2023        64  22,063 | 0.04167 / 0.1213 | 0.04160 / 0.1419 | 0.04153 / 0.1465 |       +20.7%
  UEFA Euro 2024                51  12,969 | 0.03969 / 0.1141 | 0.03950 / 0.1501 | 0.03945 / 0.1573 |       +37.9%

============================================================================================
2. FEATURE IMPORTANCE (GAIN & PERMUTATION) & LEAVE-ONE-GROUP-OUT (LOGO) ABLATION
============================================================================================

  Top 15 Features by XGBoost Normalized Gain | Top 15 by Test Permutation Importance (dRMSE):
  Rank Gain Feature                  NormGain  |  Perm Feature                  Perm dRMSE
  ---- ---------------------------- -----------+------------------------------ -----------
  1    role_CDM                        0.0473  |  ball_dist_to_def_goal          +0.000345
  2    visible_area_sqm                0.0430  |  epv_before                     +0.000178
  3    prev_dy                         0.0392  |  n_att_visible                  +0.000100
  4    cover_density_per_1000sqm       0.0356  |  att_forward_space              +0.000096
  5    nearest_cover_x_diff            0.0325  |  prev_dx                        +0.000068
  6    zone_wide                       0.0320  |  prev_speed_proxy               +0.000045
  7    def_compactness_std             0.0312  |  n_def_visible                  +0.000031
  8    role_CB                         0.0301  |  presser_x                      +0.000027
  9    local_def_10m                   0.0290  |  presser_ahead_of_line          +0.000023
  10   presser_ahead_of_line           0.0289  |  n_cover_goal_side              +0.000022
  11   epv_before                      0.0272  |  def_compactness_std            +0.000020
  12   zone_half_space                 0.0270  |  ball_dist_to_touchline         +0.000018
  13   ball_dist_to_touchline          0.0260  |  ball_x                         +0.000018
  14   dist_presser_to_goal_line_ray    0.0250  |  def_line_depth_x               +0.000015
  15   ball_y                          0.0248  |  def_score_diff                 +0.000012

  Leave-One-Group-Out (LOGO) Ablation (Full 52-col baseline: RMSE=0.04116, r=0.1582):
  Dropped Feature Group          Cols  Test RMSE   RMSE Drop   Test r    r Drop
  ------------------------------ ---- ---------- ----------- -------- ---------
  Game State                        5    0.04107   -0.000094   0.1754   -0.0172
  Momentum & Closing                5    0.04123   +0.000060   0.1487   +0.0095
  Core Teammate Cover               6    0.04112   -0.000042   0.1652   -0.0070
  Passing-Lane Obstruction          2    0.04116   -0.000005   0.1596   -0.0014
  Compactness & Defensive Line      3    0.04111   -0.000060   0.1689   -0.0107
  Local 10m/15m Superiority         5    0.04121   +0.000043   0.1504   +0.0078
  Visibility & Global Counts        6    0.04111   -0.000059   0.1673   -0.0091

============================================================================================
3. DDQ RANKING STABILITY ACROSS 5 MODEL ARCHITECTURES (Test Defenders n >= 15)
============================================================================================
  Eligible test defenders (CB/FB/WB/CDM, n >= 15): 127

  5x5 Spearman Rank Correlation (rho):
  Estimator          4-Outcome Deco Val-Weighted E       XGB Full Hybrid GAT+XGB      R-Learner
  4-Outcome Decomp           1.0000         0.5390         0.3133         0.3216         0.4124
  Val-Weighted Ens           0.5390         1.0000         0.8735         0.7732         0.5707
  XGB Full                   0.3133         0.8735         1.0000         0.6968         0.5445
  Hybrid GAT+XGB             0.3216         0.7732         0.6968         1.0000         0.4695
  R-Learner                  0.4124         0.5707         0.5445         0.4695         1.0000

  5x5 Kendall's Tau:
  Estimator          4-Outcome Deco Val-Weighted E       XGB Full Hybrid GAT+XGB      R-Learner
  4-Outcome Decomp           1.0000         0.3853         0.2148         0.2213         0.2853
  Val-Weighted Ens           0.3853         1.0000         0.7030         0.5801         0.4041
  XGB Full                   0.2148         0.7030         1.0000         0.5131         0.3841
  Hybrid GAT+XGB             0.2213         0.5801         0.5131         1.0000         0.3331
  R-Learner                  0.2853         0.4041         0.3841         0.3331         1.0000
  Mean pairwise Spearman rho = 0.5515 | Mean pairwise Kendall tau = 0.4024

============================================================================================
4. UNOBSERVED CONFOUNDING SENSITIVITY ANALYSIS (TIPPING-POINT STRESS TEST)
============================================================================================
  Test delta_epv_6s SD = 0.04167 | Policy P(pi=1) = 21.38% | Counterfactual P(pi=1, A=0) = 17.09%
   delta_confound   % of SD  Policy AIPW (Full Shift)   Policy AIPW (CF-Only)  Beats Obs?  Beats Hold?
           0.0000     0.00%                   0.00173                 0.00173        True         True
           0.0005     1.20%                   0.00183                 0.00181        True         True
           0.0010     2.40%                   0.00194                 0.00190        True         True
           0.0015     3.60%                   0.00205                 0.00198        True         True
           0.0020     4.80%                   0.00216                 0.00207        True         True
           0.0025     6.00%                   0.00226                 0.00216        True         True
           0.0030     7.20%                   0.00237                 0.00224        True         True
           0.0035     8.40%                   0.00248                 0.00233        True         True
           0.0040     9.60%                   0.00258                 0.00241        True         True
           0.0045    10.80%                   0.00269                 0.00250        True         True
           0.0050    12.00%                   0.00280                 0.00258        True         True

  Tipping Point vs. Observed Defenders (+0.00301):
    Conservative (all commits shifted)  : delta* = 0.00599 (14.36% of delta_epv SD)
    Counterfactual-only (pi=1 & A=0)    : delta* = 0.00749 (17.96% of delta_epv SD)
  Tipping Point vs. Always Hold (+0.00366):
    Conservative (all commits shifted)  : delta* = 0.00903 (21.68% of delta_epv SD)
    Counterfactual-only (pi=1 & A=0)    : delta* = 0.01130 (27.12% of delta_epv SD)

============================================================================================
5. EXPORTING STRATIFIED 30-CLIP MANUAL FOOTAGE VERIFICATION SAMPLE
============================================================================================
  Saved results\manual_label_audit_sample.csv (30 stratified clips: 5 per stratum x 6 strata)
Saved results\figures\fig6_scientific_validation.png

Verified results\figures\fig6_scientific_validation.png | 538.1 KB | shape=4920x1916 px
Saved results/final_validation_metrics.json | Total runtime: 46.6s
```

## 4. Warnings, Errors, or Observations
- **Minor Cosmetic Warning**: `LightGBM 4.7.0` `eval_set` deprecation warning (zero effect on outputs).
- **4/4 Unseen-Tournament Win**: Zero-leakage LOTO (fresh 3-tournament xT per fold) confirmed strict monotonic improvement `No-Cover < XGB Full < 4-Outcome Decomposed` across all 4 tournaments (`+20.7%` to `+60.3%` relative Pearson `r` lift).

## 5. Git Status & Commit Metadata
- **Parent Commit (Session 6)**: `ef6fd05`
- **Target Commit Message**: `feat(session-7): zero-leakage 4-tournament LOTO, LOGO feature ablation, DDQ stability, confounding sensitivity & footage audit sample`
- **Push Target**: `origin main`
