# Commit or Contain — CSE490D Final Report & Presentation Summary

> **Research Question:** When an outfield defender engages a ball-carrier under pressure, should they **Commit** (step in to tackle/challenge) or **Hold/Contain** (delay and protect space), and how does multi-player 360 teammate cover alter the optimal counterfactual decision?

---

## 1. Dataset, Splits & Ground-Truth Target
- **Source:** Hudl StatsBomb 360 Open Data across 4 international tournaments (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, `UEFA Euro 2024`) — **230 paired matches** (`2,360.15 MB` raw JSON, `0` corrupted/skipped files).
- **Engagements:** **63,550** 360-linked `Pressure` events (`63,515` outfield engagements after excluding `35` `GK/Other` rows; `0` null cells across `42` columns).
- **Anti-Leakage Splits (`seed=42`, stratified by competition, strictly grouped by `match_id`):**
  - `train`: **161 matches** (`45,110` outfield rows, `71.0%`)
  - `val`: **34 matches** (`9,349` outfield rows, `14.7%`)
  - `test`: **35 matches** (`9,056` outfield rows, `14.3%`)
  - Cross-split `match_id` overlap: **0**.
- **Train-Only 16×12 Expected Threat (xT) Grid:** Fitted exclusively on `161` training matches (`151,674` open-play passes, `133,510` carries, `3,820` open-play shots; converged in `46` value-iteration steps, `max_diff = 1e-5`). Sanity values: own box `(10, 40)` = `0.0043`, midfield `(60, 40)` = `0.0114`, penalty spot `(108, 40)` = `0.1207`, max = `0.2460`.
- **Action & Outcome Labeling (Attacking-Right Frame toward `(120, 40)`):**
  - `action = 1 (Commit)` (`19.61%` overall): `Duel (Tackle)`, `Dribbled Past` (prevents survivorship bias), or `Foul Committed` within `<= 2.0s` and `<= 4` events (`commit_won = 30.19%`).
  - `action = 0 (Hold)` (`80.39%` overall): containment without a lunge/foul.
  - `delta_epv = epv_after - epv_before` over `<= 5` events or `<= 6.0s` (**negative = threat suppressed / good defense**; **positive = threat increased**).

---

## 2. Held-Out Test-Set Model Comparison (`9,056` rows, `35` unseen matches)
- **Propensity Model `P(Commit | s)`:** Test ROC-AUC = **`0.6858`**, Brier = **`0.15239`** (stabilized IPW clipped to `[0.2, 5.0]`, range `[0.237, 3.894]`).
- **Commit-Success Model `P(commit_won | s)`:** Test ROC-AUC = **`0.6033`**, Brier = **`0.21535`**.

| Model | Overall RMSE | Overall MAE | Commit RMSE | Hold RMSE | R² | Pearson r |
|---|---:|---:|---:|---:|---:|---:|
| Trivial Mean Baseline | `0.04166` | `0.01471` | `0.05604` | `0.03702` | `0.0005` | `0.0278` |
| Model C: XGB No-Cover (Base, 23 cols) | `0.04130` | `0.01465` | `0.05592` | `0.03656` | `0.0177` | `0.1345` |
| Model B: LGBM Full (IPW, 34 cols) | `0.04130` | `0.01465` | `0.05574` | `0.03664` | `0.0175` | `0.1329` |
| Model E: GAT-MSE 360 (CUDA) | `0.04130` | `0.01546` | **`0.05534`** | `0.03679` | `0.0177` | `0.1369` |
| Model F: Hybrid GAT+XGB (IPW, 45 cols) | `0.04124` | `0.01464` | `0.05589` | **`0.03649`** | `0.0203` | `0.1451` |
| Model A: XGB Full (IPW, 34 cols) | `0.04123` | `0.01462` | `0.05578` | `0.03651` | `0.0210` | `0.1467` |
| **Decomposed Commit + XGB Hold** | **`0.04120`** | **`0.01458`** | `0.05568` | `0.03651` | **`0.0223`** | **`0.1513`** |

---

## 3. Key Tactical & Modeling Findings
1. **360 Cover-Feature Ablation Proof:** Adding the 11 multi-player 360 cover/context features (`Model A: XGB Full`) over 1v1/ball-only `Model C: XGB No-Cover` improved every held-out metric (`+9.1%` relative Pearson r from `0.1345` to `0.1467`, `+0.0033` R², `-0.000070` RMSE).
2. **Cover-Defender Gradient (Calibrated `tau_val_p80 = 0.00574`):** Optimal Commit rate scales monotonically with goal-side defensive cover:
   - **0 goal-side cover (isolated):** `16.26%` optimal commit (`MeanCalAdv = -0.00347` — strong **Hold/Contain** signal)
   - **1 goal-side cover:** `17.47%` optimal commit (`MeanCalAdv = -0.00221`)
   - **2+ goal-side cover:** `22.82%` optimal commit (`MeanCalAdv = -0.00204`)
   - **Pitch zone separation:** `wide` channels strongly favor containment (`13.95%` optimal commit) vs. urgent disruption in `central` (`28.70%`) and `half_space` (`29.40%`) zones.
3. **Graph Attention vs. Tabular Complementarity:** Retraining `Model E (GATv2Conv)` with masked IPW `MSELoss` yielded the **best Commit-subset RMSE (`0.05534`)** across all 7 models, while `Model F (Hybrid GAT+XGB)` achieved the **best Hold-subset RMSE (`0.03649`)**.
4. **Decomposed Commit Dominance:** Explicitly factoring `EV_commit(s) = P(win | s) * EV_win(s) + (1 - P(win | s)) * EV_lost(s)` achieved the best overall RMSE (`0.04120`), MAE (`0.01458`), R² (`0.0223`), and Pearson r (`0.1513`).

---

## 4. Top 10 Defenders by Calibrated DDQ (`CB / FB/WB / CDM`, `n >= 30`, 5-Fold Match-Grouped OOF)
| Rank | Player | Team | Role | Engagements | Actual Commit% | Optimal Commit% | Alignment% | Mean DDQ EPV Saved | Total DDQ EPV Saved |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Daniel O'Shaughnessy | Finland | CB | 30 | 20.0% | 16.7% | 70.0% | `+0.00786` | `+0.2357` |
| 2 | Mariana Angeles Benavidez | Costa Rica Women's | CB | 30 | 6.7% | 50.0% | 50.0% | `+0.00731` | `+0.2192` |
| 3 | Lisa Boattin | Italy Women's | FB/WB | 43 | 14.0% | 11.6% | 79.1% | `+0.00650` | `+0.2796` |
| 4 | Alicia Balicoco Barker | Philippines Women's | FB/WB | 41 | 14.6% | 29.3% | 70.7% | `+0.00634` | `+0.2599` |
| 5 | Nadine Riesen | Switzerland Women's | FB/WB | 53 | 15.1% | 17.0% | 79.2% | `+0.00576` | `+0.3052` |
| 6 | Ashley Marie Lawrence | Canada Women's | FB/WB | 37 | 16.2% | 10.8% | 73.0% | `+0.00543` | `+0.2010` |
| 7 | Merih Demiral | Turkey | CB | 59 | 13.6% | 40.7% | 59.3% | `+0.00446` | `+0.2632` |
| 8 | Allyson Swaby | Jamaica Women's | CB | 44 | 18.2% | 36.4% | 59.1% | `+0.00399` | `+0.1754` |
| 9 | Dougenie Kerbie Joseph | Haiti Women's | CB | 35 | 17.1% | 42.9% | 51.4% | `+0.00386` | `+0.1352` |
| 10 | Moeka Minami | Japan Women's | CB | 45 | 17.8% | 35.6% | 60.0% | `+0.00381` | `+0.1713` |

---

## 5. Honest Limitations & Future Work
- **Static 360 Snapshots vs. 25Hz Optical Tracking:** StatsBomb 360 provides single-frame player coordinates at the moment of `Pressure` without continuous velocities or body orientation. We approximate momentum from the preceding `Carry`/`Pass` within `3.0s`; future validation on 25Hz broadcast/optical tracking (e.g., SkillCorner / IDSSE) can incorporate exact closing speed and defender hip angle.
- **Unobserved Micro-Kinematic Selection Bias:** Defenders selectively commit when unmeasured cues (e.g., a heavy attacker touch) favor winning the ball, creating a raw selection offset (`mean(Commit) < mean(Hold)`). We mitigate this via stabilized IPW (`Propensity AUC = 0.6858`) and a validation-only P80 threshold calibration (`tau = 0.00574`, yielding `21.41%` test optimal commit rate vs. `20.62%` empirical).
- **Camera Visibility Truncation:** Off-screen defenders outside the StatsBomb 360 `visible_area` polygon are unobserved; `visible_area_sqm` is explicitly included as a model feature to control for camera-crop effects.
