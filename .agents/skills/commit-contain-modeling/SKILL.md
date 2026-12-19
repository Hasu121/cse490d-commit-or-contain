---
name: commit-contain-modeling
description: Modeling architecture and causal evaluation guidelines for Commit-or-Contain defensive decision quality, including propensity IPW, two-head GBDT baselines, no-cover ablations, two-head PyTorch GAT, and DDQ.
---

# Commit-or-Contain Modeling Skill

## Splitting & Reproducibility
- Strictly split by `match_id` (`70%` train / `15%` validation / `15%` test) with `seed=42`.
- Fit all scalers, encoders, propensity models, and outcome models exclusively on the training split.

## Propensity Modeling & IPW
- Estimate treatment propensity `e(s) = P(Commit | s)` using calibrated classifiers on state features `s`.
- Check positivity/overlap and apply stabilized or clipped Inverse Probability Weighting (IPW) to reduce selection bias when estimating counterfactual outcomes and evaluating policy value.

## Tabular Baselines (T-Learner / Two-Head GBDTs)
- Train two-head (T-learner) **XGBoost** and **LightGBM** models predicting:
  - `mu_1(s) = E[delta_epv | s, A = Commit]`
  - `mu_0(s) = E[delta_epv | s, A = Hold]`
- Estimate Conditional Average Treatment Effect (CATE): `tau(s) = mu_1(s) - mu_0(s)` (where lower `delta_epv` favors the defender).

## No-Cover Ablation
- Re-train the tabular baselines with all **360 defensive cover / teammate-positioning features removed** to quantify the incremental predictive and decision-making value of off-ball 360 spatial context.

## Graph Neural Network: Two-Head PyTorch GAT
- Represent each 360 freeze-frame as a spatial player graph (nodes: visible teammates, opponents, ball carrier, pressing defender; edges: k-NN or distance-weighted spatial relations).
- Train a **two-head PyTorch Geometric Graph Attention Network (GAT)** with shared graph encoder and separate Commit (`A=1`) and Hold (`A=0`) outcome heads.

## Defender Decision Quality (DDQ)
- Define **DDQ** by comparing each defender's observed decision against the model-estimated counterfactual optimal action (`argmin_a mu_a(s)`), measuring expected `delta_epv` saved or lost per pressure decision, and aggregate by player and defensive role (e.g., CB vs. FB) with minimum sample thresholds.
