# Session 2 Audit — Ground-Truth Labeling, Train-Only xT, Features & 360 Graph Builder

## 1. Session Goal & Files Created
- **Goal**: Build `src/2_build_dataset.py` to generate match-grouped 70/15/15 splits, fit a train-only 16x12 Karun Singh Expected Threat (xT) grid, anchor all 360-linked `Pressure` engagements in the attacking-right coordinate frame, label Commit vs. Hold (`action`, `commit_won`, `delta_epv`), engineer spatial + cover + momentum tabular features, and construct 1-to-1 aligned PyTorch Geometric 360 graphs.
- **Files Created (Tracked)**:
  - `src/2_build_dataset.py`
  - `data/processed/splits.json`
  - `results/xt_grid.npy`
  - `results/xt_grid_summary.json`
  - `audits/session_2_audit.md`
- **Local Ignored Artifacts Generated**:
  - `data/processed/engagements.parquet` (`10.08 MB`, `63,550 rows x 42 cols`)
  - `data/processed/graphs.pt` (`558.41 MB`, `63,550 PyG Data graphs`)
- **Scope Verification**: No ML models were trained in Session 2.

## 2. Data & Anti-Leakage Sanity Checks
- **Strict Match-Grouped Split (`seed=42`, stratified by competition)**:
  - `train`: `161` matches (`45,132` rows, `71.02%`)
  - `val`: `34` matches (`9,354` rows, `14.72%`)
  - `test`: `35` matches (`9,064` rows, `14.26%`)
  - **Cross-split `match_id` overlap**: `0` (verified in both `splits.json` and `engagements.parquet`).
- **Train-Only xT Fitting**:
  - 16x12 Karun Singh xT value-iteration grid fitted **exclusively** on the `161` training matches (`151,674` open-play passes, `133,510` carries, `3,820` open-play shots), converging in `46` iterations (`max_diff = 0.000010`).
  - Sanity values: own box `(10, 40)` = `0.004318`, midfield `(60, 40)` = `0.011449`, attacking corner `(116, 4)` = `0.017178`, penalty spot `(108, 40)` = `0.120714`, max = `0.246023`.
- **Coordinate Convention Verification (Attacking-Right Frame)**:
  - Pressure event and 360 freeze-frame coordinates transformed via `(120 - x, 80 - y)` so the attacking ball-carrier progresses toward `(120, 40)` (the defended goal) and goal-side cover teammates satisfy `cover_x > presser_x` (`nearest_cover_x_diff > 0`).
  - Verified on 5 real sample engagements below: in all 5 rows, `presser_x >= ball_x` and `nearest_cover_x_diff` is strictly positive (`+5.24m` to `+8.91m`), and turnovers yield negative `delta_epv` while shots yield positive `delta_epv`.
- **Null Check & Alignment**:
  - `0` null cells across all `42` columns.
  - `engagements.parquet` (`63,550` rows) and `graphs.pt` (`63,550` graphs) verified 1-to-1 aligned via `eng_idx`.
- **Git Raw/Processed Data Exclusion**:
  - `git status --ignored -s` confirms `!! data/processed/engagements.parquet`, `!! data/processed/graphs.pt`, and `!! data/raw/` are all ignored.

## 3. Exact Terminal Output (`python src/2_build_dataset.py`)
```text
============================================================================
STEP 1: MATCH-GROUPED SPLITS (seed=42, stratified by competition)
============================================================================
Total paired matches: 230
  train: 161 matches
  val  : 34 matches
  test : 35 matches
  Cross-split match_id overlap: 0

============================================================================
STEP 2: TRAIN-ONLY 16x12 EXPECTED THREAT (xT) GRID
============================================================================
  n_train_matches             : 161
  n_passes                    : 151674
  n_carries                   : 133510
  n_shots                     : 3820
  iterations                  : 46
  final_max_diff              : 0.000010
  min_xt                      : 0.001223
  max_xt                      : 0.246023
  own_box_xt_10_40            : 0.004318
  midfield_xt_60_40           : 0.011449
  attacking_corner_xt_116_4   : 0.017178
  penalty_spot_xt_108_40      : 0.120714

============================================================================
STEP 3: EXTRACTING ENGAGEMENTS, FEATURES & 360 GRAPHS
============================================================================
Total 360-linked Pressure candidates : 63,550
Dropped (missing location)           : 0
Dropped (missing actor in 360 frame) : 0
Final engagements retained           : 63,550

--- Split Row & Match Counts ---
  train: 161 matches | 45,132 rows (71.02%)
  val  :  34 matches |  9,354 rows (14.72%)
  test :  35 matches |  9,064 rows (14.26%)
  Verified 0 overlapping match_ids in engagements.parquet.

--- Action Class Balance ---
  Hold   (0): 51,085 (80.39%)
  Commit (1): 12,465 (19.61%)

--- Commit Won Breakdown (action == 1 only) ---
  Lost (0):  8,702 (69.81%)
  Won  (1):  3,763 (30.19%)

--- Outcome Reason Breakdown ---
  progression    : 35,771 (56.29%)
  turnover       : 19,138 (30.11%)
  foul_won       :  4,709 ( 7.41%)
  shot           :  3,155 ( 4.96%)
  foul_won_box   :    534 ( 0.84%)
  no_change      :    174 ( 0.27%)
  penalty        :     69 ( 0.11%)

--- delta_epv Distribution by Action ---
  Group              N      Mean       Std       P01       P05       P50       P95       P99
  Hold (0)      51,085   0.00344   0.03779  -0.04166  -0.02089  -0.00051   0.03603   0.17824
  Commit (1)    12,465   0.00032   0.05235  -0.05723  -0.02643  -0.00045   0.01560   0.13464

--- delta_epv Distribution by Defender Role ---
  Role             N  Commit%      Mean       Std       P01       P05       P50       P95       P99
  CB           8,309   24.61%   0.00633   0.06593  -0.08146  -0.03554  -0.00202   0.09188   0.30241
  FB/WB       10,880   24.28%   0.00349   0.04613  -0.05723  -0.02528  -0.00103   0.05180   0.21284
  CDM         12,740   22.66%   0.00241   0.03992  -0.04254  -0.02285  -0.00077   0.03409   0.13820
  CM/AM       14,088   17.80%   0.00203   0.03166  -0.02910  -0.01835  -0.00027   0.01956   0.10719
  ATT         17,498   13.55%   0.00134   0.02272  -0.02606  -0.01518   0.00000   0.01493   0.09790
  GK/Other        35   37.14%   0.18904   0.30258  -0.19641  -0.09342   0.04592   0.73146   0.78197

--- 5 Sample Engagements (Coordinate Orientation Check) ---
       match_id defender_role     ball_x  presser_x  n_cover_goal_side  nearest_cover_x_diff  action  delta_epv outcome_reason
0       3788741         FB/WB  71.202859  71.799999                  1              8.911851       0  -0.010953       turnover
100     3788741           ATT  21.813366  27.599998                  2              8.062248       0   0.002405    progression
1000    3788744         FB/WB  83.165980  84.700001                  2              5.840206       0   0.088019           shot
5000    3788758         CM/AM  66.659686  66.700001                  4              6.434541       0  -0.010203       turnover
10000   3794685         CM/AM  90.593269  92.200001                  2              5.237881       0  -0.000844       foul_won

--- Null Counts ---
  Total null cells across all 42 columns: 0

--- Output File Sizes & Runtime ---
  data/processed/engagements.parquet : 10.08 MB (63,550 rows x 42 cols)
  data/processed/graphs.pt           : 558.41 MB (63,550 graphs)
  results/xt_grid.npy                : (12, 16) (saved)
  Total runtime                      : 98.4s
```

## 4. Warnings, Errors, or Anomalies
- **None.** All 63,550 360-linked `Pressure` candidates retained (`0` dropped for missing location or actor), `0` JSON errors, `0` null values, and `0` cross-split match leaks.

## 5. Git Status & Commit Metadata
Pre-commit `git status --ignored -s`:
```text
?? data/
?? results/
?? src/2_build_dataset.py
!! data/processed/engagements.parquet
!! data/processed/graphs.pt
!! data/raw/
```
- **Parent Commit (Session 1)**: `17412ae`
- **Target Commit Message**: `feat(session-2): build ground-truth labels, train-only xT, features, and 360 graphs`
- **Push Target**: `origin main`
