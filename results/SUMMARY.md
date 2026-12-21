# Commit or Contain (v2 Final) — CSE490D Report & Presentation Summary

> **Research Question:** When an outfield defender engages a ball-carrier under pressure, should they **Commit** (step in to tackle/challenge) or **Hold/Contain** (delay and protect space), and how does multi-player 360 teammate cover alter the optimal counterfactual decision?

---

## 1. v2 Dataset, Strict Presser Attribution & Ground-Truth Targets
- **Source:** Hudl StatsBomb 360 Open Data across 4 international tournaments (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, `UEFA Euro 2024`) — **230 paired matches** (`2,360.15 MB` raw JSON, `0` corrupted/skipped files).
- **Engagements:** **63,515** outfield 360-linked `Pressure` engagements (`35` `GK/Other` excluded; `69` columns, `0` nulls), aligned 1-to-1 with `63,515` PyTorch Geometric graphs (`10-d` node features, `6-d` directed edge features).
- **Anti-Leakage Splits (`seed=42`, stratified by competition, strictly grouped by `match_id`):**
  - `train`: **161 matches** (`45,110` rows, `71.02%`) | `val`: **34 matches** (`9,349` rows, `14.72%`) | `test`: **35 matches** (`9,056` rows, `14.26%`) | Cross-split overlap: **0**.
- **Strict Presser Attribution:** `action = 1 (Commit)` requires the **exact same pressing player** (`ev.player.id == pressure.player.id`) to execute `Duel(Tackle)`, `Dribbled Past`, or `Foul Committed` within `<= 2.0s` & `<= 4` events — cleanly excluding `1,265` (`1.99%`) teammate-only interventions (`Commit = 17.61%`, `commit_won = 29.86%`; `Hold = 82.39%`).
- **Train-Only 16×12 xT & Multi-Horizon `delta_epv`:** Fitted strictly on `161` training matches (`151,674` open-play passes, `133,510` carries, `3,820` shots). Primary target `delta_epv_6s` (`<= 6.0s` / `<= 5` events), plus `delta_epv_3s` and `delta_epv_10s` for horizon robustness, and 4 mutually exclusive outcome flags (`y_progression 56.58%`, `y_turnover 30.12%`, `y_foul 8.35%`, `y_shot 4.95%`).

---

## 2. Propensity Model & IPW Covariate Balance
- **Propensity `P(Commit | s)`:** Test ROC-AUC = **`0.6887`**, Brier = **`0.14032`** (Platt-calibrated on `val`).
- **Kish Effective Sample Size (ESS):** Commit = **`5,934.9` (`75.4%`)** | Hold = **`36,714.6` (`98.6%`)**.
- **Covariate Balance (`|SMD|` across 8 key covariates):** Mean `|SMD|` reduced from **`0.1265` -> `0.0349`** (all 8 covariates `< 0.065`, well below the `0.10` causal balance threshold; e.g., `presser_closing_cos`: `0.2377 -> 0.0368`, `n_cover_goal_side`: `0.1518 -> 0.0104`, `epv_before`: `0.0243 -> 0.0004`).

---

## 3. Held-Out Test-Set 10-Model Benchmark (`9,056` rows, `35` unseen matches)

| Model | Overall RMSE | Overall MAE | Commit RMSE | Hold RMSE | R² | Pearson r (95% Match-Block CI) |
|---|---:|---:|---:|---:|---:|---:|
| Trivial Mean Baseline | `0.04166` | `0.01472` | `0.05142` | `0.03910` | `0.0005` | `0.0277` `[0.0057, 0.0537]` |
| Model C: XGB No-Cover (Base, 30 cols) | `0.04137` | `0.01474` | `0.05117` | `0.03880` | `0.0142` | `0.1221` `[0.0734, 0.1696]` |
| Model G: CatBoost Full (IPW, 52 cols) | `0.04125` | `0.01463` | `0.05165` | `0.03849` | `0.0201` | `0.1496` `[0.0919, 0.2108]` |
| Model E: GATv2Conv-MSE (10-d/6-d, CUDA) | `0.04118` | `0.01512` | `0.05118` | `0.03855` | `0.0232` | `0.1528` `[0.1045, 0.1986]` |
| Model A: XGB Full (IPW, 52 cols) | `0.04116` | `0.01466` | `0.05123` | `0.03851` | `0.0241` | `0.1582` `[0.1038, 0.2143]` |
| Model H1: 2-Way Decomp Commit + XGB Hold | `0.04114` | `0.01463` | `0.05113` | `0.03851` | `0.0252` | `0.1622` `[0.1015, 0.2223]` |
| Model F: Hybrid GAT+XGB (IPW, 63 cols) | `0.04120` | `0.01470` | `0.05138` | `0.03852` | `0.0222` | `0.1644` `[0.1009, 0.2261]` |
| Model B: LightGBM Full (IPW, 52 cols) | `0.04105` | **`0.01463`** | `0.05070` | `0.03853` | `0.0293` | `0.1763` `[0.1230, 0.2323]` |
| Model I: Val-Weighted Ensemble | `0.04103` | **`0.01463`** | `0.05100` | `0.03840` | `0.0306` | `0.1922` `[0.1374, 0.2475]` |
| **Model H2: 4-Outcome Decomposed** | **`0.04085`** | `0.01470` | **`0.05048`** | **`0.03832`** | **`0.0390`** | **`0.2013`** `[0.1350, 0.2667]` |

- **Paired Match-Block Bootstrap (1,000 resamples):** `Ensemble vs. No-Cover` is highly significant (**`dRMSE = +0.000351`, `p = 0.0020`**; **`dr = +0.0713`, `p = 0.0020`**).
- **Why 4-Outcome Decomposed Wins:** Factoring `sum_k P(k | s, a) * E[delta_epv | s, a, k]` across `{turnover, progression, foul, shot}` and using the exact identity `delta_epv = -epv_before` on turnovers eliminates regression noise on 30.1% of engagements, pushing `R²` to **`0.0390`** and `Pearson r` to **`0.2013`**.

---

## 4. Causal Learners, AIPW Off-Policy Value & Generalization
- **Cross-Paradigm CATE Agreement:** T-Learner Ensemble CATE strongly agrees with both dedicated causal learners on held-out test engagements: **DR/AIPW Learner** (`Spearman rho = 0.7692`, `r = 0.5917`) and **Nie-Wager R-Learner** (`Spearman rho = 0.7471`, `r = 0.5817`).
- **AIPW Off-Policy Value Evaluation (Test Set, Lower `delta_epv` = Better Defense):**
  - `Always Hold (0% commit)`: `+0.00366` `[+0.00262, +0.00477]`
  - `Observed Defender Policy (18.52% commit)`: `+0.00301` `[+0.00202, +0.00405]`
  - **`Our Policy (Val-P80 Calibrated, 21.38% commit)`**: **`+0.00173`** `[+0.00028, +0.00346]` (**`-42.5%`** EPV conceded at matched commit budget)
  - **`R-Learner Policy (Val-P80, 21.22% commit)`**: **`+0.00160`** `[+0.00007, +0.00345]` (**`-46.8%`** EPV conceded at matched commit budget)
- **Tactical Gradient (`Val-P80`):**
  - Goal-side cover: `0 cover: 16.56%` < `1 cover: 18.54%` < `2+ cover: 22.50%`
  - Pitch zone: `wide: 16.43%` vs `central: 25.91%` / `half_space: 26.89%`
- **Multi-Horizon & Unseen-Tournament Generalization:** `XGB Full` beats `XGB No-Cover` across all three horizons (`3s: r 0.199 -> 0.214`, `6s: r 0.122 -> 0.158`, `10s: r 0.109 -> 0.146`) AND on completely unseen **UEFA Euro 2024** (`51` matches, `12,969` rows: `RMSE 0.03908 -> 0.03893`, `R² 0.0175 -> 0.0251`, `r 0.1341 -> 0.1620`, **`+20.8%` relative r**).

---

## 5. Top 10 Defenders by Empirical Bayes DDQ (`CB / FB/WB / CDM`, `n >= 30`, 5-Fold OOF)
| Rank | Player | Team | Role | Engagements | Commit% | Alignment% | Raw DDQ | EB-Shrunk DDQ |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | Jack Hendry | Scotland | CB | 33 | 3.0% | 81.8% | `+0.00302` | **`+0.00182`** |
| 2 | Risa Shimizu | Japan Women's | FB/WB | 36 | 11.1% | 83.3% | `+0.00286` | **`+0.00175`** |
| 3 | José Diogo Dalot Teixeira | Portugal | FB/WB | 42 | 19.0% | 81.0% | `+0.00211` | **`+0.00172`** |
| 4 | Allyson Swaby | Jamaica Women's | CB | 44 | 15.9% | 65.9% | `+0.00345` | **`+0.00161`** |
| 5 | Robin Gosens | Germany | FB/WB | 36 | 16.7% | 80.6% | `+0.00214` | **`+0.00153`** |
| 6 | Bendegúz Bolla | Hungary | FB/WB | 38 | 21.1% | 78.9% | `+0.00179` | **`+0.00145`** |
| 7 | Angela Beard | Philippines Women's | CB | 39 | 15.4% | 74.4% | `+0.00534` | **`+0.00143`** |
| 8 | Ricardo Iván Rodríguez Araya | Switzerland | CB | 119 | 21.8% | 58.8% | `+0.00253` | **`+0.00142`** |
| 9 | Ondrej Celustka | Czech Republic | CB | 49 | 18.4% | 67.3% | `+0.00209` | **`+0.00131`** |
| 10 | Milos Veljkovic | Serbia | CB | 36 | 22.2% | 75.0% | `+0.00155` | **`+0.00131`** |

---

## 6. Honest Limitations & Future Work
- **Static 360 Snapshots vs. 25Hz Tracking:** StatsBomb 360 lacks continuous player velocities and body orientation; we approximate closing kinematics via `presser_closing_cos` and preceding `Carry`/`Pass` momentum. Future validation on 25Hz optical tracking (SkillCorner / IDSSE) can directly incorporate closing speed and hip angle.
- **Unobserved Confounding in Extrapolated `Always Commit`:** While stabilized IPW balances observed covariates (`mean |SMD| = 0.0349`), extrapolating `100%` Commit to low-propensity states still faces unmeasured touch-quality selection; therefore, budget-matched `Val-P80` policies (`~21%` commit rate) provide the most credible comparison against observed defenders (`18.5%`).

---

## 7. Session 7: Final Scientific Validation (`src/5_final_validation.py`)
- **Zero-Leakage 4-Tournament LOTO (Fresh 3-Tournament xT Refitted Per Fold):**
  | Held-Out Tournament | Matches | Rows | No-Cover RMSE / r | XGB Full RMSE / r | 4-Outcome RMSE / r | 4-Out Rel. r Lift |
  |---|---:|---:|---:|---:|---:|---:|
  | UEFA Euro 2020 | 51 | 13,990 | `0.04131` / `0.1028` | `0.04116` / `0.1320` | **`0.04102` / `0.1577`** | **`+53.4%`** |
  | FIFA World Cup 2022 | 64 | 14,493 | `0.03788` / `0.1023` | `0.03777` / `0.1168` | **`0.03753` / `0.1641`** | **`+60.3%`** |
  | Women's World Cup 2023 | 64 | 22,063 | `0.04167` / `0.1213` | `0.04160` / `0.1419` | **`0.04153` / `0.1465`** | **`+20.7%`** |
  | UEFA Euro 2024 | 51 | 12,969 | `0.03969` / `0.1141` | `0.03950` / `0.1501` | **`0.03945` / `0.1573`** | **`+37.9%`** |
- **Feature Importance & LOGO Ablation:** Top test permutation drivers are `ball_dist_to_def_goal`, `epv_before`, `n_att_visible`, `att_forward_space`, and `prev_dx`. In 7-group LOGO ablation, **Momentum & Closing** (`dRMSE = +0.000060`, `dr = -0.0095`) and **Local 10m/15m Superiority** (`dRMSE = +0.000043`, `dr = -0.0078`) carry the largest non-redundant single-group signal while collinear 360 cover subsets partially substitute for one another when dropped individually.
- **DDQ Ranking Stability (`127` Test Defenders, `n >= 15`):** Across 5 distinct model families (`4-Outcome Decomposed`, `Val-Weighted Ensemble`, `XGB Full`, `Hybrid GAT+XGB`, `R-Learner`), pairwise EB-DDQ rankings achieve mean **Spearman $\rho = 0.5515$** (up to `0.8735` between Ensemble & XGB Full, `0.7732` Ensemble & Hybrid GAT+XGB) and mean **Kendall $\tau = 0.4024$**.
- **Unobserved Confounding Sensitivity (Tipping-Point Stress Test):** `Our Val-P80 Policy` (`21.38%` commit) beats both `Observed Defenders` (`+0.00301`) and `Always Hold` (`+0.00366`) across the **entire `[0.0000, 0.0050]` stress grid**. Under the conservative full-commit shift, it requires hidden bias **`delta* = 0.00599` (`14.36%` of `delta_epv` SD)** to lose to Observed Defenders (`0.00749` / `17.96%` SD counterfactual-only) and **`delta* = 0.00903` (`21.68%` of SD)** to lose to Always Hold (`0.01130` / `27.12%` SD counterfactual-only).
- **Manual Footage Verification:** Exported `30` stratified clips (`5` per stratum × `6` Commit/Hold outcome strata) to `results/manual_label_audit_sample.csv` for teammate video cross-checking.
