# Commit or Contain (v2 Final + Session 9 Scientific Audit) — CSE490D Summary

> **Research Question:** When an outfield defender engages a ball-carrier under pressure on a `120 × 80 yd` pitch, should they **Commit** (step in to tackle/challenge) or **Hold/Contain** (delay and protect space), and how do multi-player 360 teammate cover and outcome structure shape the counterfactual risk-reward trade-off?

---

## 1. v2 Dataset, Units, Strict Presser Attribution & Ground-Truth Targets
- **Source & Coordinate Units:** Hudl StatsBomb 360 Open Data across 4 international tournaments (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, `UEFA Euro 2024`) — **230 paired matches** (`2,360.15 MB` raw JSON, `0` corrupted/skipped files). All spatial coordinates and distance thresholds are in **StatsBomb yards (`yd`, `120 × 80 yd` pitch)**; legacy column suffixes (`_10m`, `_15m`, `_sqm`) store values in yards and square yards respectively.
- **Engagements:** **63,515** outfield 360-linked `Pressure` engagements (`35` `GK/Other` excluded; `69` columns, `0` nulls), aligned 1-to-1 with `63,515` PyTorch Geometric graphs (`10-d` node features, `6-d` directed edge features, `<= 40 yd` edges).
- **Anti-Leakage Splits (`seed=42`, stratified by competition, strictly grouped by `match_id`):**
  - `train`: **161 matches** (`45,110` rows, `71.02%`) | `val`: **34 matches** (`9,349` rows, `14.72%`) | `test`: **35 matches** (`9,056` rows, `14.26%`) | Cross-split overlap: **0**.
- **Strict Presser Attribution:** `action = 1 (Commit)` requires the **exact same pressing player** (`ev.player.id == pressure.player.id`) to execute `Duel(Tackle)`, `Dribbled Past`, or `Foul Committed` within `<= 2.0s` & `<= 4` events — cleanly excluding `1,265` (`1.99%`) teammate-only interventions (`Commit = 17.61%`, `commit_won = 29.86%`; `Hold = 82.39%`).
- **Train-Only 16×12 xT & Multi-Horizon `delta_epv`:** Fitted strictly on `161` training matches (`151,674` open-play passes, `133,510` carries, `3,820` shots). Primary target `delta_epv_6s` (`<= 6.0s` / `<= 5` events), plus `delta_epv_3s` and `delta_epv_10s` for horizon robustness, and 4 mutually exclusive outcome flags (`y_progression 56.58%`, `y_turnover 30.12%`, `y_foul 8.35%`, `y_shot 4.95%`).

---

## 2. Propensity Model & IPW Covariate Balance
- **Propensity `P(Commit | s)`:** Test ROC-AUC = **`0.6887`**, Brier = **`0.14032`** (Platt-calibrated on `val`).
- **Kish Effective Sample Size (ESS):** Commit = **`5,934.9` (`75.4%`)** | Hold = **`36,714.6` (`98.6%`)**.
- **Covariate Balance (`|SMD|` across 8 key covariates):** Mean `|SMD|` reduced from **`0.1265` -> `0.0349`** (all 8 covariates `< 0.065`, below the `0.10` balance threshold; e.g., `presser_closing_cos`: `0.2377 -> 0.0368`, `n_cover_goal_side`: `0.1518 -> 0.0104`, `epv_before`: `0.0243 -> 0.0004`).

---

## 3. Clean 2×2 Cover × Decomposition Ablation (`src/7_session9_fixes.py`, `35` Unseen Test Matches)

To avoid conflating **multi-player 360 cover context** (`30` No-Cover cols vs. `52` Full cols) with **4-outcome decomposition** (direct regression vs. $\sum_k P(k \mid s,a)\cdot E[\Delta\text{EPV} \mid s,a,k]$ using exact $\Delta\text{EPV} = -\text{EPV}_{\text{before}}$ on turnovers), Session 9 evaluates the full $2 \times 2$ grid on the exact same 35 held-out test matches (`9,056` rows):

| Model | 360 Cover (22 cols) | 4-Outcome Decomp | Overall RMSE | R² | Pearson r |
|---|:---:|:---:|---:|---:|---:|
| `XGB No-Cover` (30 cols) | No | No | `0.04137` | `0.0142` | `0.1221` |
| `XGB Full` (52 cols) | Yes | No | `0.04116` | `0.0241` | `0.1582` |
| `4-Outcome No-Cover` (30 cols) | No | Yes | `0.04107` | `0.0287` | `0.1717` |
| **`4-Outcome Full` (52 cols)** | **Yes** | **Yes** | **`0.04085`** | **`0.0390`** | **`0.2013`** |
| `Val-Weighted Ensemble` (reference) | Yes | Mix | `0.04103` | `0.0306` | `0.1922` |

### Paired Match-Block Bootstrap (`1,000` Resamples Over `35` Test `match_id`s, `seed=42`)
- **(a) Isolated Cover Lift in GBDT (`XGB Full` vs. `XGB No-Cover`):**
  - `dRMSE = +0.000208` (`95% CI [-0.000070, +0.000505]`, one-sided `p = 0.0700`) | `dr = +0.0361` (`95% CI [-0.0117, +0.0895]`, `p = 0.0740`)
- **(b) Isolated Cover Lift in 4-Outcome (`4-Outcome Full` vs. `4-Outcome No-Cover`):**
  - `dRMSE = +0.000218` (`95% CI [-0.000046, +0.000480]`, one-sided `p = 0.0510`) | `dr = +0.0296` (`95% CI [-0.0088, +0.0688]`, `p = 0.0660`)
- **(c) Isolated Decomposition Lift Without Cover (`4-Outcome No-Cover` vs. `XGB No-Cover`):**
  - `dRMSE = +0.000305` (`95% CI [-0.000046, +0.000690]`, one-sided **`p = 0.0420`**) | `dr = +0.0497` (`95% CI [-0.0077, +0.1082]`, **`p = 0.0430`**)
- **(d) Isolated Decomposition Lift With Cover (`4-Outcome Full` vs. `XGB Full`):**
  - `dRMSE = +0.000316` (`95% CI [-0.000028, +0.000717]`, one-sided **`p = 0.0380`**) | `dr = +0.0431` (`95% CI [-0.0086, +0.1008]`, `p = 0.0550`)
- **(e) Combined Architecture + Cover Lift (`Val-Weighted Ensemble` vs. `XGB No-Cover` — *not* cover alone):**
  - `dRMSE = +0.000345` (`95% CI [+0.000107, +0.000598]`, **`p = 0.0020`**) | `dr = +0.0701` (`95% CI [+0.0236, +0.1211]`, **`p = 0.0020`**)
- **(f) Combined 4-Outcome Decomp + Cover Lift (`4-Outcome Full` vs. `XGB No-Cover` — *not* cover alone):**
  - `dRMSE = +0.000523` (`95% CI [+0.000108, +0.000933]`, **`p = 0.0020`**) | `dr = +0.0793` (`95% CI [+0.0204, +0.1381]`, **`p = 0.0050`**)

**Scientific Interpretation:** 4-outcome decomposition provides the largest single jump (`p = 0.038–0.043`), while adding the 22 multi-player 360 cover features adds a consistent, nearly identical incremental gain (`dRMSE ~ +0.00021`, `dr ~ +0.030–0.036`, marginal `p = 0.051–0.074` on the 35-match test split) on top of *both* architectures — and improves out-of-sample Pearson `r` on **4 out of 4 unseen tournaments** in zero-leakage LOTO. Meanwhile, Session 7's **LOGO ablation** showed that dropping the 6-column *Core Teammate Cover* subset alone shifted `XGB Full` `r` from `0.1582 -> 0.1652` because raw cover counts overlap with *Local 10 yd/15 yd Superiority* (`dr = -0.0078` when dropped) and *Momentum & Closing* (`dr = -0.0095` when dropped).

---

## 4. Full 11-Model Held-Out Test Benchmark (`9,056` rows, `35` unseen matches)

| Model | Overall RMSE | Overall MAE | Commit RMSE | Hold RMSE | R² | Pearson r (95% Match-Block CI) |
|---|---:|---:|---:|---:|---:|---:|
| Trivial Mean Baseline | `0.04166` | `0.01472` | `0.05142` | `0.03910` | `0.0005` | `0.0277` `[0.0057, 0.0537]` |
| Model C: XGB No-Cover (Base, 30 cols) | `0.04137` | `0.01474` | `0.05117` | `0.03880` | `0.0142` | `0.1221` `[0.0734, 0.1696]` |
| Model G: CatBoost Full (IPW, 52 cols) | `0.04125` | `0.01463` | `0.05165` | `0.03849` | `0.0201` | `0.1496` `[0.0919, 0.2108]` |
| Model E: GATv2Conv-MSE (10-d/6-d, CUDA) | `0.04118` | `0.01512` | `0.05118` | `0.03855` | `0.0232` | `0.1528` `[0.1045, 0.1986]` |
| Model A: XGB Full (IPW, 52 cols) | `0.04116` | `0.01466` | `0.05123` | `0.03851` | `0.0241` | `0.1582` `[0.1038, 0.2143]` |
| Model H1: 2-Way Decomp Commit + XGB Hold | `0.04114` | `0.01463` | `0.05113` | `0.03851` | `0.0252` | `0.1622` `[0.1015, 0.2223]` |
| Model F: Hybrid GAT+XGB (IPW, 63 cols) | `0.04120` | `0.01470` | `0.05138` | `0.03852` | `0.0222` | `0.1644` `[0.1009, 0.2261]` |
| Model H2-Base: 4-Outcome No-Cover (30 cols) | `0.04107` | `0.01474` | **`0.05043`** | `0.03862` | `0.0287` | `0.1717` `[0.1016, 0.2355]` |
| Model B: LightGBM Full (IPW, 52 cols) | `0.04105` | **`0.01463`** | `0.05070` | `0.03853` | `0.0293` | `0.1763` `[0.1230, 0.2323]` |
| Model I: Val-Weighted Ensemble | `0.04103` | **`0.01463`** | `0.05100` | `0.03840` | `0.0306` | `0.1922` `[0.1374, 0.2475]` |
| **Model H2: 4-Outcome Full (52 cols)** | **`0.04085`** | `0.01470` | `0.05048` | **`0.03832`** | **`0.0390`** | **`0.2013`** `[0.1350, 0.2667]` |

---

## 5. Causal Learners & Exploratory AIPW Off-Policy Valuation
- **Cross-Paradigm CATE Agreement:** T-Learner Ensemble CATE strongly correlates with both dedicated causal learners on held-out test engagements: **DR/AIPW Learner** (`Spearman rho = 0.7692`, `r = 0.5917`) and **Nie-Wager R-Learner** (`Spearman rho = 0.7471`, `r = 0.5817`).
- **Exploratory AIPW Off-Policy Value Table (Test Set, Lower `delta_epv` = Better Defense):**
  - `Always Hold (0.00% commit)`: `+0.00366` `[+0.00262, +0.00477]`
  - `Observed Defender Policy (18.52% commit)`: `+0.00301` `[+0.00202, +0.00405]`
  - `Our Policy (Val-P80 Calibrated, 21.38% commit)`: `+0.00173` `[+0.00028, +0.00346]`
  - `R-Learner Policy (Val-P80, 21.22% commit)`: `+0.00160` `[+0.00007, +0.00345]`
  - `Always Commit (100.00% commit)`: `+0.00013` `[-0.00254, +0.00290]`
  - **Critical Exploratory Caveat:** Because `Always Commit` (`+0.00013`, wide CI) scores *lower* than `Val-P80` (`+0.00173`) — even though blanket tackling every ball-carrier is tactically untenable — static 360 snapshots suffer from residual unobserved micro-kinematic confounding (defenders selectively commit when 25 Hz closing speed, body orientation, or a heavy attacker touch favors winning the ball). Therefore, AIPW off-policy numbers are reported **strictly as exploratory diagnostics**, *not* as a proven `-42.5%` real-world threat reduction.
- **Tactical Decision Gradient (`Val-P80` Budget-Matched Threshold):**
  - Goal-side cover (`<= 25 yd`): `0 cover: 16.56%` < `1 cover: 18.54%` < `2+ cover: 22.50%`
  - Pitch zone: `wide: 16.43%` vs. `central: 25.91%` / `half_space: 26.89%`

---

## 6. Zero-Leakage 4-Tournament LOTO, DDQ Stability & Confounding Tipping Points
- **Zero-Leakage 4-Tournament LOTO (Fresh 3-Tournament xT Refitted Per Fold):**
  | Held-Out Tournament | Matches | Rows | No-Cover RMSE / r | XGB Full RMSE / r | 4-Outcome Full RMSE / r | 4-Out vs. No-Cover r Lift |
  |---|---:|---:|---:|---:|---:|---:|
  | UEFA Euro 2020 | 51 | 13,990 | `0.04131` / `0.1028` | `0.04116` / `0.1320` | **`0.04102` / `0.1577`** | `+53.4%` |
  | FIFA World Cup 2022 | 64 | 14,493 | `0.03788` / `0.1023` | `0.03777` / `0.1168` | **`0.03753` / `0.1641`** | `+60.3%` |
  | Women's World Cup 2023 | 64 | 22,063 | `0.04167` / `0.1213` | `0.04160` / `0.1419` | **`0.04153` / `0.1465`** | `+20.7%` |
  | UEFA Euro 2024 | 51 | 12,969 | `0.03969` / `0.1141` | `0.03950` / `0.1501` | **`0.03945` / `0.1573`** | `+37.9%` |
- **DDQ Ranking Stability (`127` Test Defenders, `n >= 15`):** Across 5 distinct model families (`4-Outcome Full`, `Val-Weighted Ensemble`, `XGB Full`, `Hybrid GAT+XGB`, `R-Learner`), pairwise EB-DDQ rankings achieve mean **Spearman $\rho = 0.5515$** (`0.8735` Ensemble vs. XGB Full; `0.3133–0.5390` for 4-Outcome vs. direct models) and mean **Kendall $\tau = 0.4024$**.
- **Confounding Tipping-Point Sensitivity:** Adding a uniform hidden penalty `delta_confound` to `Val-P80` Commit evaluations crosses Observed Defenders (`+0.00301`) at **`delta* = 0.00599` (`14.36%` of `delta_epv_6s` SD)** (`0.00749` / `17.96%` SD counterfactual-only) and Always Hold (`+0.00366`) at **`delta* = 0.00903` (`21.68%` of SD)**.

---

## 7. Top 10 Defenders by Empirical Bayes DDQ (`CB / FB/WB / CDM`, `n >= 30`, 5-Fold OOF)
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

## 8. Verified References
1. **Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019).** *Actions Speak Louder than Goals: Valuing Player Actions in Soccer*, Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining, pp. 1851–1861.
2. **Kim, H., Seo, S., Choi, H., Boomstra, T., Yoon, J., & Park, C. (2026).** *Better Prevent than Tackle: Valuing Defense in Soccer Based on Graph Neural Networks*, MIT Sloan Sports Analytics Conference (arXiv:2512.10355).
3. **Lee, M., Jo, G., Hong, M., Bauer, P., & Ko, S.-K. (2025).** *exPress: Contextual Valuation of Individual Players Within Pressing Situations in Soccer*, MIT Sloan Sports Analytics Conference.
4. **Umemoto, R. & Fujii, K. (2023).** *Evaluation of Team Defense Positioning by Computing Counterfactuals Using StatsBomb 360 Data*, Hudl StatsBomb Conference.
5. **Kakka, J. (2026).** *Beyond the First Defender in Football Pressing*, Hudl Performance Insights Conference.
6. **Singh, K. (2019).** *Introducing Expected Threat (xT)*, Karun.in Football Analytics.
7. **Nie, X. & Wager, S. (2021).** *Quasi-Oracle Estimation of Heterogeneous Treatment Effects*, Biometrika, 108(2), 299–319.
8. **Brody, S., Alon, U., & Yahav, E. (2022).** *How Attentive are Graph Attention Networks? (GATv2)*, ICLR.
