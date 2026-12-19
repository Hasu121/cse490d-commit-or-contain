# Session 3.5 Audit — Selection-Bias Calibration, GAT-MSE Retraining & Hybrid GAT+XGBoost

## 1. Session Goal & Files Created/Modified
- **Goal**: Resolve the two findings from Session 3's external evaluation on the exact same match-grouped splits (`seed=42`):
  1. Retrain `Model E (GATv2Conv)` with masked IPW-weighted `MSELoss` + gradient clipping (`max_norm=1.0`) so it optimizes conditional mean (`RMSE`/`R²`).
  2. Build `Model F (Hybrid GAT+XGBoost)` combining `FULL_FEATURES` with GAT attention scalars (`gat_mean_cover_attn`, `gat_max_cover_attn`, `gat_ball_attn`) and train-fitted 8-d PCA of GAT presser embeddings.
  3. Implement the explicit **Decomposed Commit Estimator** (`P(win|s) * EV_win(s) + (1 - P(win|s)) * EV_lost(s)`) and calibrate the decision boundary offset `tau` strictly on `val` (80th percentile of `val advantage_commit`) to remove the unobserved micro-kinematic selection offset.
  4. Recompute zero-leakage 5-fold match-grouped OOF `results/player_ddq.csv` with inner-val `tau` calibration inside every fold.
- **Files Created / Modified (Tracked)**:
  - `src/3b_refine_models.py` (created)
  - `results/metrics.json` (updated)
  - `results/player_ddq.csv` (updated)
  - `audits/session_3b_audit.md` (created)
- **Local Ignored Artifacts Generated/Updated**:
  - `models/gat_mse_commit_contain.pt`
  - `models/xgb_hybrid_commit.json`, `models/xgb_hybrid_hold.json`
  - `data/processed/test_predictions.parquet` (`2.41 MB`, updated with GAT-MSE, Hybrid, Decomposed Commit, attention scalars, and calibrated decision columns)

## 2. Data & Anti-Leakage Sanity Checks
- **Splits**: Identical to Session 3 (`train=45,110` / 161 matches, `val=9,349` / 34 matches, `test=9,056` / 35 matches; `0` cross-split `match_id` overlap; `35` `GK/Other` rows excluded).
- **Zero-Leakage GAT & PCA**: `GAT-MSE` trained strictly on `train` (early stopping on `val`); 8-d `PCA` of 64-d GAT presser embeddings fitted strictly on `train` (`99.89%` explained variance).
- **Zero-Leakage Calibration (`tau`)**:
  - Held-out test boundary `tau_val_p80 = 0.00574` (`tau_val_mean = 0.00352`) computed strictly on `val`.
  - 5-fold OOF `results/player_ddq.csv` uses an inner match-grouped `80/20` split (`GroupShuffleSplit`) inside each fold so both early stopping and `tau` never touch the held-out OOF fold.
- **Git Exclusion Check**: `git status --ignored -s` confirms `!! data/processed/*.parquet`, `!! data/processed/graphs.pt`, `!! data/raw/`, and `!! models/` are all ignored.

## 3. Exact Terminal Output (`python src/3b_refine_models.py`)
```text
Device: cuda (NVIDIA GeForce RTX 4060 Laptop GPU)
==================================================================================
SESSION 3.5: DATA, PROPENSITY & IPW (IDENTICAL SPLITS TO SESSION 3)
==================================================================================
Outfield engagements: 63,515 (train=45,110, val=9,349, test=9,056)
Propensity -> Test ROC-AUC: 0.6858 | Brier: 0.15239

==================================================================================
STEP 1: RETRAINING MODEL E (GATv2Conv with Masked IPW MSELoss on CUDA)
==================================================================================
  [GAT-MSE Epoch 01/40] train_mse=0.145495 | val_mse=0.223997 | lr=1.0e-03
  [GAT-MSE Epoch 02/40] train_mse=0.145070 | val_mse=0.223784 | lr=1.0e-03
  [GAT-MSE Epoch 05/40] train_mse=0.144189 | val_mse=0.223908 | lr=1.0e-03
  [GAT-MSE Epoch 06/40] train_mse=0.144176 | val_mse=0.223040 | lr=1.0e-03
  [GAT-MSE Epoch 10/40] train_mse=0.143841 | val_mse=0.223510 | lr=5.0e-04
  [GAT-MSE Epoch 11/40] train_mse=0.143129 | val_mse=0.220724 | lr=5.0e-04
  [GAT-MSE Epoch 15/40] train_mse=0.142780 | val_mse=0.221034 | lr=2.5e-04
  [GAT-MSE] Early stopping at epoch 18 (best epoch=11, best val_mse=0.220724)
  Model E (GAT-MSE) -> Test RMSE: 0.04130 | MAE: 0.01546 | R2: 0.0177 | r: 0.1369

==================================================================================
STEP 2: TRAINING MODEL F (HYBRID GAT + XGBOOST)
==================================================================================
  Fitted 8-d PCA on train GAT presser embeddings (explained variance = 99.89%)
  Model F (Hybrid GAT+XGB) -> Test RMSE: 0.04124 | R2: 0.0203 | r: 0.1451

Computing zero-leakage 5-fold match-grouped OOF Calibrated Player DDQ...

====================================================================================
UPDATED TEST-SET MODEL COMPARISON TABLE (Session 3.5)
====================================================================================
  Model                                 RMSE       MAE  CommitRMSE   HoldRMSE       R2  Pearson r
  -------------------------------- --------- --------- ----------- ---------- -------- ----------
  Trivial Mean Baseline              0.04166   0.01471     0.05604    0.03702   0.0005     0.0278
  Model C: XGB No-Cover (Base)       0.04130   0.01465     0.05592    0.03656   0.0177     0.1345
  Model A: XGB Full (IPW)            0.04123   0.01462     0.05578    0.03651   0.0210     0.1467
  Model B: LGBM Full (IPW)           0.04130   0.01465     0.05574    0.03664   0.0175     0.1329
  Model E: GAT-MSE 360 (CUDA)        0.04130   0.01546     0.05534    0.03679   0.0177     0.1369
  Model F: Hybrid GAT+XGB (IPW)      0.04124   0.01464     0.05589    0.03649   0.0203     0.1451
  Decomposed Commit + XGB Hold       0.04120   0.01458     0.05568    0.03651   0.0223     0.1513

  Best primary model selected       : decomp_commit_xgb
  Commit-Success Model D (test)     : ROC-AUC=0.6033 | Brier=0.21535
  Primary val tau (P80 / Mean)      : tau_p80=0.00574 | tau_mean=0.00352
  Decomposed val tau (P80 / Mean)   : tau_p80=0.00574 | tau_mean=0.00352
  Test OptCommit% (P80 vs Mean tau) : 21.41% vs 32.11% (Empirical Commit% = 20.62%)

====================================================================================
UPDATED TACTICAL SANITY CHECKS (Test Split, Primary=decomp_commit_xgb, tau=val_P80)
====================================================================================

  By defender_role:
  Role            N  ActualCommit%  CalOptCommit%   Aligned%   MeanCalAdv
  CB          1,293         25.21%         38.98%     54.22%      0.00149
  FB/WB       1,532         25.52%         23.76%     64.43%     -0.00202
  CDM         1,766         25.82%         24.80%     61.49%     -0.00192
  CM/AM       2,018         18.19%         16.90%     71.56%     -0.00301
  ATT         2,447         13.36%         11.93%     78.95%     -0.00370

  By n_cover_goal_side (0 vs 1 vs 2+):
  CoverBin        N  ActualCommit%  CalOptCommit%   Aligned%   MeanCalAdv
  0             652         24.69%         16.26%     68.25%     -0.00347
  1           1,591         23.51%         17.47%     69.33%     -0.00221
  2+          6,813         19.55%         22.82%     67.55%     -0.00204

  By pitch_zone:
  Zone              N  ActualCommit%  CalOptCommit%   Aligned%   MeanCalAdv
  central       1,791         17.76%         28.70%     65.27%     -0.00108
  half_space    2,663         19.56%         29.40%     64.48%     -0.00082
  wide          4,602         22.34%         13.95%     70.93%     -0.00338

====================================================================================
UPDATED CALIBRATED PLAYER DDQ LEADERBOARD (CB / FB/WB / CDM, n >= 30 | 421 defenders)
====================================================================================

  --- Top 10 Defenders by Calibrated Mean DDQ EPV Saved ---
                     player_name           team_name primary_role  n_engagements  commit_rate  optimal_commit_rate  alignment_rate  mean_ddq_epv_saved  total_ddq_epv_saved
           Daniel O''Shaughnessy             Finland           CB             30     0.200000             0.166667        0.700000            0.007858             0.235739
Mariana De Los Angeles Benavidez  Costa Rica Women's           CB             30     0.066667             0.500000        0.500000            0.007306             0.219170
                    Lisa Boattin       Italy Women's        FB/WB             43     0.139535             0.116279        0.790698            0.006502             0.279577
          Alicia Balicoco Barker Philippines Women's        FB/WB             41     0.146341             0.292683        0.707317            0.006339             0.259888
                   Nadine Riesen Switzerland Women's        FB/WB             53     0.150943             0.169811        0.792453            0.005759             0.305207
 Ashley Elizabeth Marie Lawrence      Canada Women's        FB/WB             37     0.162162             0.108108        0.729730            0.005434             0.201044
                   Merih Demiral              Turkey           CB             59     0.135593             0.406780        0.593220            0.004461             0.263194
                   Allyson Swaby     Jamaica Women's           CB             44     0.181818             0.363636        0.590909            0.003985             0.175355
   Dougenie Tabita Kerbie Joseph       Haiti Women's           CB             35     0.171429             0.428571        0.514286            0.003864             0.135225
                    Moeka Minami       Japan Women's           CB             45     0.177778             0.355556        0.600000            0.003806             0.171291

  --- Bottom 10 Defenders by Calibrated Mean DDQ EPV Saved ---
               player_name             team_name primary_role  n_engagements  commit_rate  optimal_commit_rate  alignment_rate  mean_ddq_epv_saved  total_ddq_epv_saved
            Thị Diễm My Lê       Vietnam Women's           CB             70     0.128571             0.685714        0.414286           -0.002777            -0.194415
             Emily Ann Fox United States Women's        FB/WB             34     0.235294             0.264706        0.558824           -0.002858            -0.097183
                Clare Hunt     Australia Women's           CB             38     0.210526             0.631579        0.421053           -0.002889            -0.109770
            Milan Škriniar              Slovakia           CB             35     0.228571             0.485714        0.457143           -0.002916            -0.102060
             Šime Vrsaljko               Croatia        FB/WB             33     0.242424             0.303030        0.575758           -0.002926            -0.096565
            Aldana Cometti     Argentina Women's           CB             39     0.461538             0.384615        0.461538           -0.003246            -0.126590
  Magdalena Lilly Eriksson        Sweden Women's           CB             47     0.170213             0.489362        0.468085           -0.003673            -0.172619
                 Joe Rodon                 Wales           CB             62     0.193548             0.387097        0.483871           -0.005828            -0.361348
Fabiola Villalobos Morales    Costa Rica Women's           CB             38     0.263158             0.473684        0.473684           -0.006621            -0.251600
               Noko Matlou  South Africa Women's           CB             36     0.166667             0.416667        0.472222           -0.009688            -0.348751

Saved: data\processed\test_predictions.parquet (2.41 MB)
Saved: results\player_ddq.csv (812 players)
Saved: results\metrics.json
Total runtime: 256.2s
```

## 4. Key Improvements & Warnings
- **GAT-MSE Fix Confirmed**: Switching `Model E` from Huber to masked IPW `MSELoss` improved `R²` from `-0.0051` to **`+0.0177`**, `Pearson r` from `0.0465` to **`0.1369`**, `RMSE` from `0.04178` to **`0.04130`**, and achieved the **lowest `CommitRMSE` (`0.05534`) of all 7 models**.
- **Decomposed Commit Estimator Wins Overall**: Explicitly factoring `ev_commit_decomp = P(win|s)*EV_win(s) + (1-P(win|s))*EV_lost(s)` achieved the **best overall Test RMSE (`0.04120`), MAE (`0.01458`), R² (`0.0223`), and Pearson r (`0.1513`)**.
- **Hybrid GAT+XGB (`Model F`)**: Achieved the **best `HoldRMSE` (`0.03649`)** and strong overall `RMSE` (`0.04124`, `R² = 0.0203`), outperforming LightGBM Full, XGB No-Cover, and standalone GAT-MSE.
- **Calibration Fix Confirmed**: Calibrating `tau_val_p80 = 0.00574` on `val` brought test `OptCommit%` from `~95%` to **`21.41%`** (matching empirical `20.62%`), with clean tactical separation across cover (`0 cover: 16.26% < 1 cover: 17.47% < 2+ cover: 22.82%`) and pitch zones (`wide: 13.95%` vs `central: 28.70%` / `half_space: 29.40%`).
- **Minor Deprecation Warning**: `LightGBM 4.7.0` `eval_set` deprecation warning (cosmetic only).

## 5. Git Status & Commit Metadata
Pre-commit `git status --ignored -s`:
```text
 M results/metrics.json
 M results/player_ddq.csv
?? src/3b_refine_models.py
!! data/processed/engagements.parquet
!! data/processed/graphs.pt
!! data/processed/test_predictions.parquet
!! data/raw/
!! models/
```
- **Parent Commit (Session 3)**: `91fb302`
- **Target Commit Message**: `feat(session-3b): calibrate decision boundary, retrain GAT-MSE, and add Hybrid GAT+XGB`
- **Push Target**: `origin main`
