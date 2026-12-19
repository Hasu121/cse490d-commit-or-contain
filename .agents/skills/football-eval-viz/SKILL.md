---
name: football-eval-viz
description: Visualization standards for producing publication-grade 300-DPI mplsoccer freeze-frame decision plots, CB vs. FB pitch-zone heatmaps, model and ablation benchmark charts, and DDQ leaderboards.
---

# Football Evaluation & Visualization Skill

## Output Standards
- Save all figures under `results/figures/` at **300 DPI** (`dpi=300`, `bbox_inches="tight"`).
- Use clean, colorblind-safe palettes, legible typography, and explicit legends/annotations.

## Required Figure Families
1. **mplsoccer Freeze-Frame Decision Plots**:
   - Render 120x80 StatsBomb pitches with `mplsoccer.Pitch`.
   - Plot visible-area polygon, ball carrier, pressing defender, teammates, opponents, and covering defenders.
   - Annotate predicted `mu_Commit`, `mu_Hold`, `tau(s)`, actual action taken, and realized `delta_epv`.
2. **CB vs. FB Pitch-Zone Heatmaps**:
   - Compare optimal Commit vs. Hold recommendation rates and CATE (`tau`) across pitch zones stratified by defender role (Center Backs vs. Full Backs).
3. **Model & Ablation Benchmark Charts**:
   - Compare RMSE/MAE, calibration, and IPW policy value across XGBoost, LightGBM, No-Cover Ablation, and Two-Head PyTorch GAT.
4. **DDQ Leaderboard**:
   - Ranked horizontal bar/lollipop chart of top and bottom defenders by Defender Decision Quality (DDQ) with sample counts (`n` pressures) and role labels.
