# Session 4 Audit — Publication-Ready Visuals, Report Summary & GitHub README

## 1. Session Goal & Files Created
- **Goal**: Build `src/4_evaluate_and_plot.py` to generate 4 publication-grade 300-DPI figures in `results/figures/`, visually verify zero label overlaps and crisp dimensions, write the copy-pasteable CSE490D report summary in `results/SUMMARY.md`, and create the root GitHub showcase `README.md`.
- **Files Created (Tracked)**:
  - `src/4_evaluate_and_plot.py`
  - `results/figures/fig1_freeze_frame_decisions.png` (`404.1 KB`, `4754x2179 px`)
  - `results/figures/fig2_tactical_decision_boundaries.png` (`444.3 KB`, `3992x1924 px`)
  - `results/figures/fig3_model_benchmark_ablation.png` (`536.9 KB`, `4482x2016 px`)
  - `results/figures/fig4_defender_ddq_leaderboard.png` (`697.0 KB`, `4210x2900 px`)
  - `results/SUMMARY.md`
  - `README.md`
  - `audits/session_4_audit.md`

## 2. Data, Visual Quality & Anti-Leakage Sanity Checks
- **Strict Read-Only Evaluation**: `src/4_evaluate_and_plot.py` reads strictly from held-out `data/processed/test_predictions.parquet`, `results/metrics.json`, `results/player_ddq.csv`, and only the 2 selected test-set freeze-frames from `data/raw/statsbomb_360/three-sixty/`. No models were retrained or modified.
- **Visual Inspection Verified**: All 4 generated PNGs were directly inspected after rendering; minor callout/header overlaps identified in initial drafts of Fig 2, Fig 3, and Fig 4 were fixed and re-verified to be completely overlap-free at 300 DPI.
- **File Size Verification**: Every PNG in `results/figures/` exceeds `400 KB` (well above the `50 KB` threshold).
- **Git Raw/Model Exclusion**: `git status --ignored -s` confirms `!! data/processed/engagements.parquet`, `!! data/processed/graphs.pt`, `!! data/processed/test_predictions.parquet`, `!! data/raw/`, and `!! models/` remain ignored.

## 3. Exact Terminal Output (`python src/4_evaluate_and_plot.py`)
```text
Saved results\figures\fig1_freeze_frame_decisions.png
Saved results\figures\fig2_tactical_decision_boundaries.png
Saved results\figures\fig3_model_benchmark_ablation.png
Saved results\figures\fig4_defender_ddq_leaderboard.png

--- Generated Figure Verification ---
  fig1_freeze_frame_decisions.png            |   404.1 KB | shape=4754x2179 px
  fig2_tactical_decision_boundaries.png      |   444.3 KB | shape=3992x1924 px
  fig3_model_benchmark_ablation.png          |   536.9 KB | shape=4482x2016 px
  fig4_defender_ddq_leaderboard.png          |   697.0 KB | shape=4210x2900 px
```

## 4. Figure Inventory & Selected Freeze-Frame Cases
- **`fig1_freeze_frame_decisions.png`**:
  - Left panel (**COMMIT**): Alidu Seidu (`Ghana`, `FB/WB`, FIFA World Cup 2022, 12') — central box edge with `2` goal-side cover defenders (`GAT Cover Attn = 0.0327`), `EV(Commit) = -0.0194`, `EV(Hold) = +0.0687`, `Calibrated Adv = +0.0824`; actual action `Commit -> Turnover` (`delta_epv = -0.0572`).
  - Right panel (**HOLD / CONTAIN**): William Saliba (`France`, `CB`, UEFA Euro 2024, 19') — isolated in wide channel with `0` goal-side cover defenders (`GAT Cover Attn = 0.0000`), `EV(Commit) = +0.0012`, `EV(Hold) = -0.0013`, `Calibrated Adv = -0.0083`; actual action `Hold -> Progression` (`delta_epv = +0.0077`).
- **`fig2_tactical_decision_boundaries.png`**: 6×4 `mplsoccer.Pitch` spatial heatmap of calibrated `OptCommit%` for `CB + FB/WB` defenders paired with grouped bar charts for `n_cover_goal_side` (`16.3% -> 17.5% -> 22.8%`) and `defender_role`.
- **`fig3_model_benchmark_ablation.png`**: 7-model Test Pearson `r` & `R²` benchmark highlighting the `+9.1%` relative Pearson `r` No-Cover Ablation gain, paired with zoomed `CommitRMSE` (`GAT-MSE` best at `0.05534`) and `HoldRMSE` (`Hybrid GAT+XGB` best at `0.03649`) panels.
- **`fig4_defender_ddq_leaderboard.png`**: Diverging lollipop chart of Top 10 vs. Bottom 10 outfield defenders (`CB / FB/WB / CDM`, `n >= 30`, `421` eligible) by Calibrated Mean DDQ EPV Saved (5-fold match-grouped OOF).

## 5. Warnings, Errors, or Anomalies
- **None.** Zero warnings, zero errors, and all 4 figures verified visually at 300 DPI.

## 6. Git Status & Commit Metadata
Pre-commit `git status --ignored -s`:
```text
?? README.md
?? results/SUMMARY.md
?? results/figures/
?? src/4_evaluate_and_plot.py
!! data/processed/engagements.parquet
!! data/processed/graphs.pt
!! data/processed/test_predictions.parquet
!! data/raw/
!! models/
```
- **Parent Commit (Session 3.5)**: `8f4a07f`
- **Target Commit Message**: `feat(session-4): add publication visuals, report summary, and GitHub README`
- **Push Target**: `origin main`
