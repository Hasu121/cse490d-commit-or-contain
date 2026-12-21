# Session 5 Audit (v2 Rebuild) — Strict Presser Attribution, Rich 360 Tactical Features & Multi-Horizon Ground Truth

## 1. Session Goal & Files Modified/Created
- **Goal**: Upgrade `src/2_build_dataset.py` cleanly in place to rebuild `data/processed/engagements.parquet` and `data/processed/graphs.pt` using the exact same match-grouped splits (`161/34/35`, `seed=42`) and train-only `16×12` xT grid, introducing:
  1. **Strict presser-specific action attribution** (`action = 1` ONLY when the exact pressing player executes `Duel(Tackle)`, `Dribbled Past`, or `Foul Committed` within `<= 2.0s` and `<= 4` events, with `team_other_commit` flagged separately).
  2. **Multi-horizon ground-truth outcomes** (`delta_epv_3s`, `delta_epv_6s`, `delta_epv_10s`) plus mutually exclusive decomposed 6s outcome flags (`y_turnover`, `y_shot`, `y_foul`, `y_progression`).
  3. **High-signal tactical, game-state, and 360 context features** (chronological `def_score_diff`, `presser_closing_cos`, `dist_presser_to_goal_line_ray`, passing-lane obstruction, defensive compactness & line depth, local 10m/15m numerical superiority, attacker forward escape space, and visibility-adjusted cover density).
  4. **Enriched PyTorch Geometric graphs** (`10-d` node features, `6-d` directed edge features, multi-horizon targets).
- **Files Modified / Created (Tracked)**:
  - `src/2_build_dataset.py` (upgraded in place)
  - `audits/session_5_audit.md` (created)
- **Local Ignored Artifacts Rebuilt**:
  - `data/processed/engagements.parquet` (`15.18 MB`, `63,515 rows x 69 cols`)
  - `data/processed/graphs.pt` (`710.95 MB`, `63,515` PyG `Data` graphs; `x=[N, 10]`, `edge_attr=[E, 6]`)
- **Scope Verification**: No ML models were trained in Session 5. `data/processed/splits.json` and `results/xt_grid.npy` remained byte-for-byte identical to Session 2.

## 2. Data & Anti-Leakage Sanity Checks
- **Strict Match-Grouped Splits**:
  - `train`: `161` matches (`45,110` rows, `71.02%`)
  - `val`: `34` matches (`9,349` rows, `14.72%`)
  - `test`: `35` matches (`9,056` rows, `14.26%`)
  - Cross-split `match_id` overlap: **`0`**.
- **Outfield Filter & Null Check**:
  - Excluded `35` `GK/Other` rows cleanly (`63,550 -> 63,515` outfield engagements); `0` dropped for missing location/actor.
  - **`0` null cells** across all `69` columns.
  - Verified `y_turnover + y_shot + y_foul + y_progression == 1` on every single row.
- **Chronological Game State**: `def_score_diff` computed strictly *prior* to each event from prior `Shot(Goal)` and `Own Goal For` events (excluding period 5 shootouts), preventing any future-goal leakage.
- **Git Exclusion Check**: `git status --ignored -s` confirms `!! data/processed/engagements.parquet`, `!! data/processed/graphs.pt`, `!! data/processed/test_predictions.parquet`, `!! data/raw/`, and `!! models/` are all ignored.

## 3. Exact Terminal Output (`python src/2_build_dataset.py`)
```text
================================================================================
STEP 1: MATCH-GROUPED SPLITS (seed=42, stratified by competition)
================================================================================
Total paired matches: 230 -> train=161, val=34, test=35
Cross-split match_id overlap: 0

================================================================================
STEP 2: TRAIN-ONLY 16x12 EXPECTED THREAT (xT) GRID
================================================================================
  Fit on 161 train matches | own_box=0.0043 | mid=0.0114 | pen_spot=0.1207 | max=0.2460

================================================================================
STEP 3: EXTRACTING v2 OUTFIELD ENGAGEMENTS, MULTI-HORIZON TARGETS & GRAPHS
================================================================================
Total 360-linked Pressure candidates : 63,550
Dropped GK/Other                     : 35
Dropped missing location/actor       : 0
Final v2 outfield engagements        : 63,515

--- Split Sizes & Zero-Leakage Check ---
  train: 161 matches | 45,110 rows (71.02%)
  val  :  34 matches |  9,349 rows (14.72%)
  test :  35 matches |  9,056 rows (14.26%)
  Verified 0 overlapping match_ids across train/val/test.
  Total null cells across all 69 columns: 0

--- Strict Presser Attribution Audit (vs. v1 19.61%) ---
  Strict presser Commit (action == 1)        : 11,187 (17.61%)  [v1 was 19.61%]
  Other-teammate-only commits (excluded!)    :  1,265 ( 1.99%)
  Any team_other_commit == 1                 :  1,294 ( 2.04%)
  Strict Hold (action == 0)                  : 52,328 (82.39%)
  Strict presser commit_won == 1             :  3,340 (29.86% of strict commits)

--- Decomposed 6s Outcome Flags ---
  y_progression  : 35,936 (56.58%)
  y_turnover     : 19,131 (30.12%)
  y_foul         :  5,305 ( 8.35%)
  y_shot         :  3,143 ( 4.95%)

--- Multi-Horizon delta_epv Summary (Commit vs. Hold) ---
  Horizon    Group            N      Mean       Std       P05       P50       P95
  3s         Hold (0)    52,328   0.00246   0.03221  -0.01836  -0.00003   0.02060
  3s         Commit (1)  11,187  -0.00072   0.04314  -0.02528   0.00000   0.01085
  6s (main)  Hold (0)    52,328   0.00335   0.03850  -0.02241  -0.00053   0.03517
  6s (main)  Commit (1)  11,187  -0.00020   0.04747  -0.02606  -0.00036   0.01490
  10s        Hold (0)    52,328   0.00396   0.04429  -0.02285  -0.00153   0.04600
  10s        Commit (1)  11,187   0.00009   0.05029  -0.02643  -0.00106   0.01674

--- New Tactical Feature Means (Commit vs. Hold) ---
  Feature                       Hold (0) Mean  Commit (1) Mean   Diff (C - H)
  n_blocked_pass_lanes                 3.8338           4.0001        +0.1663
  frac_blocked_pass_lanes              0.6057           0.6524        +0.0468
  def_compactness_std                  5.6870           5.8910        +0.2040
  presser_ahead_of_line               13.1244          10.5759        -2.5485
  local_num_adv_10m                    0.3297           0.5143        +0.1846
  att_forward_space                    7.8038           7.9294        +0.1257
  cover_density_per_1000sqm            1.2414           1.1233        -0.1180
  presser_closing_cos                  0.0260          -0.1215        -0.1475
  def_score_diff                      -0.0588          -0.0224        +0.0364

--- Output Artifacts & Graph Dimensions ---
  data/processed/engagements.parquet : 15.18 MB (63,515 rows x 69 cols)
  data/processed/graphs.pt           : 710.95 MB (63,515 graphs | x=(19, 10), edge_attr=(280, 6))
  Total runtime                      : 75.5s
```

## 4. Warnings, Errors, or Key Observations
- **No warnings or errors.**
- **Strict Presser Attribution Impact**: Removed `1,265` (`1.99%` of all rows, ~`10.2%` of v1 commits) where a *different* teammate intervened, lowering Commit rate from `19.61%` (v1) to a clean **`17.61%`** (v2).
- **Strong Tactical Feature Separation**: `Commit` engagements show sharper head-on closing (`presser_closing_cos`: `-0.1215` vs `+0.0260`), higher local 10m numerical superiority (`local_num_adv_10m`: `+0.514` vs `+0.330`), and more obstructed passing lanes (`frac_blocked_pass_lanes`: `65.2%` vs `60.6%`).

## 5. Git Status & Commit Metadata
Pre-commit `git status --ignored -s`:
```text
 M src/2_build_dataset.py
!! data/processed/engagements.parquet
!! data/processed/graphs.pt
!! data/processed/test_predictions.parquet
!! data/raw/
!! models/
```
- **Parent Commit (Session 4)**: `f452f4a`
- **Target Commit Message**: `feat(session-5): v2 strict presser attribution, multi-horizon targets, and rich 360 tactical features`
- **Push Target**: `origin main`
