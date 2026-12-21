# Session 9 Audit — Surgical Scientific Cleanup, 2×2 Ablation & Unit/Doc Sync

## 1. Session Goal & Files Created/Modified
**Session Goal:** Execute a surgical scientific cleanup without rebuilding raw/processed data (`engagements.parquet`, `graphs.pt`) or retraining the 10-model suite in `src/3_train_models.py`:
1. Disentangle **360 multi-player cover lift** from **4-outcome causal decomposition lift** via a clean **2×2 ablation** (`XGB` vs. `4-Outcome` × `30-col No-Cover` vs. `52-col Full`) and `1,000`-resample paired match-block bootstrap over the `35` unseen test matches (`9,056` rows, `seed=42`).
2. Fix StatsBomb coordinate unit labels (`m` -> `yd` / `yards`, matching StatsBomb's `120 × 80 yd` pitch specification) across plot scripts, figures, poster vector PDFs, documentation, and Overleaf bundle without modifying raw numeric feature values.
3. Audit and synchronize all bibliographic citations (correcting DEFCON to H. Kim et al., MIT Sloan 2026, `arXiv:2512.10355`, and verifying VAEP, exPress, Umemoto & Fujii, and Kakka), replace conflated `p = 0.0020` cover claims with the exact 2×2 table and isolated `p`-values, surface the Session 7 LOGO core-cover overlap finding (`r: 0.1582 -> 0.1652`), and reframe AIPW off-policy estimates strictly as **exploratory** given the `Always Commit` (`+0.00013`) unobserved-confounding diagnostic.

### Created Tracked Files
- `src/7_session9_fixes.py` — Fast surgical 2×2 ablation trainer (`4-Outcome No-Cover` on exact 30 `BASE_FEATURES`), 6-pair `1,000`-resample paired match-block bootstrap evaluator, AIPW diagnostic table printer, and metrics exporter.
- `results/session9_ablation_metrics.json` — Complete 2×2 test metrics, paired match-block bootstrap `dRMSE`/`dr` 95% CIs and one-sided `p`-values, and AIPW off-policy table with confounding warning.
- `audits/session_9_audit.md` — This end-of-session audit report.

### Modified Tracked Files
- `src/4_evaluate_and_plot.py` — Updated `m` -> `yd` labels (`<=25 yd`, `10 yd`), added `4-Outcome No-Cover (30 cols)` as the 11th benchmark bar in `fig3`, updated `fig3` callout box to report disentangled cover vs. decomposition+cover lifts, and updated `fig5` titles/annotations (`Positive Point-Estimate Cover Lift`, `B. Exploratory AIPW Off-Policy Value`).
- `src/5_final_validation.py` — Updated LOGO group display label (`Local 10yd/15yd Superiority`), LOTO match-count label (`{n} matches` instead of `{n}m`), and `fig6` Panel B title (`B. Exploratory AIPW Confounding Sensitivity`).
- `src/6_generate_poster_assets.py` — Updated Table 1 labels (`Ball dist. to goal (yd)`, `Presser-to-ball dist. (yd)`, `Local 10 yd num. adv.`) and Figure 2 Panel B title (`By local 10 yd numerical advantage`).
- `results/figures/fig1_freeze_frame_decisions.png` — Regenerated at 300 DPI (`408.9 KB`, `4754×2179 px`) with `<=25 yd` cover legend.
- `results/figures/fig3_model_benchmark_ablation.png` — Regenerated at 300 DPI (`702.8 KB`, `4612×2225 px`) with 11 models including `4-Outcome No-Cover (30 cols)` and disentangled callout box (visually verified zero text overlap).
- `results/figures/fig5_causal_validation_and_generalization.png` — Regenerated at 300 DPI (`481.2 KB`, `5507×1857 px`) with `10 yd` SMD label and exploratory AIPW framing.
- `results/figures/fig6_scientific_validation.png` — Regenerated at 300 DPI (`542.9 KB`) with `{n} matches` x-axis labels and exploratory AIPW panel header.
- `poster/figures/eda_pitch_map.pdf` (`46.0 KB`) & `poster/figures/eda_cover_outcome.pdf` (`20.2 KB`) — Regenerated lightweight vector PDFs with `yd` units.
- `poster/poster.tex` — Updated to `textscale=0.83`, shorter title, `78`-word Abstract (`< 80`), `\subsection*` headers, closed `\end{pcolumn}` on all 4 columns (`24/24` balanced environments), inward TikZ `cmp` arrows, `yd` units, verified 2×2 Table 2 + LOGO cover overlap note + exploratory AIPW framing, and 5 exact IEEE references.
- `poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip` (`171.3 KB`) — Repackaged Overleaf bundle (`poster.tex`, `researchposter.cls`, `bracu_logo.pdf`, `figures/eda_pitch_map.pdf`, `figures/eda_cover_outcome.pdf`).
- `results/SUMMARY.md` & `README.md` — Synced all tables, units (`yd`), verified references, 2×2 ablation & bootstrap `p`-values, LOGO cover overlap note, and exploratory AIPW caveats.

---

## 2. Environment & Hardware Check
- No dependency changes from Sessions 6–8 (`Python 3.11`, `xgboost`, `lightgbm`, `catboost`, `scikit-learn`, `torch` + `CUDA` RTX 4060, `mplsoccer`, `matplotlib` pinned in `requirements.txt`).
- Shell: Windows PowerShell 5.1 (no POSIX-only flags used).

---

## 3. Data, Unit, Citation & Anti-Leakage Sanity Checks
- **Untouched Core Artifacts:** `data/processed/engagements.parquet` (`63,515` outfield rows), `data/processed/graphs.pt`, `data/processed/splits.json` (`161` train / `34` val / `35` test matches, `0` `match_id` overlap, `seed=42`), and `src/1_download_data.py`–`src/3_train_models.py` were **NOT** modified or rebuilt.
- **Exact Recipe Reuse in `src/7_session9_fixes.py`:** Imported `prepare_features` and `train_4outcome_decomposed` directly from `src/3_train_models.py`, guaranteeing identical 30-column `BASE_FEATURES`, identical stabilized IPW weights (fitted strictly on `train` / evaluated cleanly without test leakage), identical hyperparameters, and identical `seed=42`.
- **Unit Sync (`m` -> `yd`):** Verified StatsBomb Open Data coordinate specification (`120 × 80 yards`). Raw feature columns and thresholds (`25.0`, `10.0`, `15.0`, `2.0`, `5.0`) remain unchanged numerically and are now accurately documented and plotted in `yd` / `sq yd`.
- **Bibliographic Audit:** Verified exact titles, authors, and venues for all 5 references:
  1. T. Decroos, L. Bransen, J. Van Haaren, and J. Davis, *"Actions speak louder than goals: Valuing player actions in soccer,"* Proc. 25th ACM SIGKDD, 2019, pp. 1851–1861 (`VAEP`).
  2. H. Kim, S. Seo, H. Choi, T. Boomstra, J. Yoon, and C. Park, *"Better prevent than tackle: Valuing defense in soccer based on graph neural networks,"* MIT Sloan Sports Analytics Conf., 2026, `arXiv:2512.10355` (`DEFCON`).
  3. M. Lee, G. Jo, M. Hong, P. Bauer, and S.-K. Ko, *"exPress: Contextual valuation of individual players within pressing situations in soccer,"* MIT Sloan Sports Analytics Conf., 2025 (`exPress`).
  4. R. Umemoto and K. Fujii, *"Evaluation of team defense positioning by computing counterfactuals using StatsBomb 360 data,"* Hudl StatsBomb Conf., 2023.
  5. J. Kakka, *"Beyond the first defender in football pressing,"* Hudl Performance Insights Conf., 2026.
- **Git Ignore Integrity:** Verified via `git status --ignored -s` that zero files under `data/raw/`, `data/processed/*.parquet`, `data/processed/*.pt`, or `models/*` are staged or untracked.

---

## 4. Exact Terminal Output

### `python src/7_session9_fixes.py`
```text
Split rows: train=45,110 val=9,349 test=9,056 | test matches=35
BASE cols=30 | FULL cols=52 | seed=42 | bootstrap=1000

2x2 ABLATION (35 unseen test matches, 9,056 rows, delta_epv_6s)
  Model                     Cover  Decomp      RMSE       R2        r
  XGB No-Cover                 no      no   0.04137   0.0142   0.1221
  XGB Full                    yes      no   0.04116   0.0241   0.1582
  4-Outcome No-Cover           no     yes   0.04107   0.0287   0.1717
  4-Outcome Full              yes     yes   0.04085   0.0390   0.2013
  Val-Weighted Ensemble       yes     mix   0.04103   0.0306   0.1922

PAIRED MATCH-BLOCK BOOTSTRAP (1000 resamples over 35 test match_ids, seed=42); positive = A better
  (a) XGB Full vs XGB No-Cover  [isolated cover lift (GBDT)]
      dRMSE=+0.000208 CI[-0.000070,+0.000505] p=0.0700 | dr=+0.0361 CI[-0.0117,+0.0895] p=0.0740
  (b) 4-Outcome Full vs 4-Outcome No-Cover  [isolated cover lift (4-Outcome)]
      dRMSE=+0.000218 CI[-0.000046,+0.000480] p=0.0510 | dr=+0.0296 CI[-0.0088,+0.0688] p=0.0660
  (c) 4-Outcome No-Cover vs XGB No-Cover  [isolated decomposition lift (no cover)]
      dRMSE=+0.000305 CI[-0.000046,+0.000690] p=0.0420 | dr=+0.0497 CI[-0.0077,+0.1082] p=0.0430
  (d) 4-Outcome Full vs XGB Full  [isolated decomposition lift (with cover)]
      dRMSE=+0.000316 CI[-0.000028,+0.000717] p=0.0380 | dr=+0.0431 CI[-0.0086,+0.1008] p=0.0550
  (e) Val-Weighted Ensemble vs XGB No-Cover  [combined architecture+cover (NOT cover alone)]
      dRMSE=+0.000345 CI[+0.000107,+0.000598] p=0.0020 | dr=+0.0701 CI[+0.0236,+0.1211] p=0.0020
  (f) 4-Outcome Full vs XGB No-Cover  [combined 4-Outcome decomp+cover (NOT cover alone)]
      dRMSE=+0.000523 CI[+0.000108,+0.000933] p=0.0020 | dr=+0.0793 CI[+0.0204,+0.1381] p=0.0050

AIPW OFF-POLICY TABLE (Session 6, test; lower = better)
  Observed Defender Policy           commit= 18.52%  EPV=+0.00301  CI[+0.00202,+0.00405]
  Always Hold                        commit=  0.00%  EPV=+0.00366  CI[+0.00262,+0.00477]
  Always Commit                      commit=100.00%  EPV=+0.00013  CI[-0.00254,+0.00290]
  Our Policy (Val-P80 Calibrated)    commit= 21.38%  EPV=+0.00173  CI[+0.00028,+0.00346]
  WARNING: Always Commit (+0.00013) scores LOWER than Val-P80 (+0.00173). Since blanket tackling is not a plausible optimal policy, this signals residual unobserved confounding (missing 25 Hz closing speed / heavy-touch kinematics in static 360 frames) and propensity extrapolation. AIPW results are therefore EXPLORATORY, not a proven real-world threat reduction.

Saved results/session9_ablation_metrics.json
```

### Regenerated Figure & Poster Asset Verification
```text
Name                                          SizeKB LastWriteTime
----                                          ------ -------------
fig1_freeze_frame_decisions.png                408.9 12/21/2026 10:49:18 PM
fig2_tactical_decision_boundaries.png          450.6 12/21/2026 10:49:18 PM
fig3_model_benchmark_ablation.png              702.8 12/21/2026 10:49:19 PM
fig4_defender_ddq_leaderboard.png              691.9 12/21/2026 10:49:19 PM
fig5_causal_validation_and_generalization.png  481.2 12/21/2026 10:49:20 PM
fig6_scientific_validation.png                 542.9 12/21/2026 10:44:49 PM
eda_cover_outcome.pdf                           20.2 12/21/2026 10:44:58 PM
eda_pitch_map.pdf                               46.0 12/21/2026 10:44:58 PM
CSE490D_Commit_or_Contain_Poster_Overleaf.zip  171.3 12/21/2026 10:47:43 PM
session9_ablation_metrics.json                   5.8 12/21/2026 10:44:47 PM
```

### `python src/6_generate_poster_assets.py` (Table 1 Verification)
```text
==================================================================================
POSTER TABLE 1 SUMMARY STATISTICS (n = 63,515 outfield engagements)
==================================================================================
  Feature                          Mean       SD      Min      Max   Missing
  ---------------------------- -------- -------- -------- -------- ---------
  Ball dist. to goal (yd)         63.30    26.41     2.70   125.76      0.0%
  Presser-to-ball dist. (yd)       3.46     2.69     0.06    96.30      0.0%
  Goal-side cover count            2.86     1.79     0.00    10.00      0.0%
  Local 10 yd num. adv.            0.36     1.23    -7.00     7.00      0.0%
  Blocked pass-lane frac.          0.61     0.26     0.00     1.00      0.0%
```

---

## 5. Warnings, Errors, or Scientific Audit Notes
- **Cosmetic LightGBM Propensity Warning:** During propensity nuisance refit inside `src/7_session9_fixes.py`, LightGBM prints its standard informational note when `early_stopping_rounds` is passed with `eval_set`; training converged cleanly with zero errors.
- **Disentangled 2×2 Scientific Takeaway:**
  - *Isolated 360 cover lift* is positive across both architectures (`+0.0361` Pearson `r` in GBDT, `p = 0.0740` / `p_RMSE = 0.0700`; `+0.0296` Pearson `r` in 4-Outcome, `p = 0.0660` / `p_RMSE = 0.0510`) and positive in every single tournament under zero-leakage 4-tournament LOTO, while single-split 35-match block-bootstrap significance is marginal (`p ≈ 0.051–0.074`).
  - *Isolated 4-outcome decomposition lift* (`+0.0497` `r` without cover, `p = 0.0430` / `p_RMSE = 0.0420`; `+0.0431` `r` with cover, `p = 0.0550` / `p_RMSE = 0.0380`) is slightly larger than the cover lift alone.
  - *Combined architecture + cover lift* (`4-Outcome Full vs. XGB No-Cover`: `dr = +0.0793`, `p = 0.0050`, `p_RMSE = 0.0020`; `Val-Weighted Ensemble vs. XGB No-Cover`: `dr = +0.0701`, `p = 0.0020`) accounts for the `p = 0.0020` figure previously cited without decomposition separation.
- **LOGO Collinearity Note:** Explicitly documented in `README.md`, `results/SUMMARY.md`, and `poster/poster.tex` that dropping the 6-column `Core Teammate Cover` group alone changed `XGB Full` test `r` from `0.1582 -> 0.1652` because spatial cover information overlaps with `Local 10yd/15yd Superiority` and `Momentum & Closing` features.
- **Exploratory AIPW Framing:** Explicitly documented across all docs, figures, and poster columns that `Always Commit` (`+0.00013`, 95% CI `[-0.00254, +0.00290]`) scores lower than `Val-P80` (`+0.00173`), diagnosing unobserved micro-kinematic selection bias in static 360 snapshots rather than proving a causal real-world `-42.5%` threat reduction.
- **Local `pdflatex` Check:** `pdflatex` is not installed on this local Windows host; `poster/poster.tex` was validated structurally (`24/24` balanced `\begin`/`\end` blocks, `4/4` `pcolumn` blocks, `78`-word abstract `< 80`, zero undefined macros) and packaged into `poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip` ready for 1-click Overleaf compilation.

---

## 6. Git Status & Commit Metadata
### Pre-Commit `git status --ignored -s`
```text
 M README.md
 M poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip
 M poster/figures/eda_cover_outcome.pdf
 M poster/figures/eda_pitch_map.pdf
 M poster/poster.tex
 M results/SUMMARY.md
 M results/figures/fig1_freeze_frame_decisions.png
 M results/figures/fig3_model_benchmark_ablation.png
 M results/figures/fig5_causal_validation_and_generalization.png
 M results/figures/fig6_scientific_validation.png
 M src/4_evaluate_and_plot.py
 M src/5_final_validation.py
 M src/6_generate_poster_assets.py
?? audits/session_9_audit.md
?? results/session9_ablation_metrics.json
?? src/7_session9_fixes.py
!! data/processed/engagements.parquet
!! data/processed/graphs.pt
!! data/processed/test_predictions.parquet
!! data/raw/
!! models/
!! src/__pycache__/
```
- **Parent Commit:** `d0b21bb` (`feat(session-8): build official BRACU CSE490D LaTeX poster, vector EDA plots, and Overleaf bundle`)
- **Commit Message:** `"fix(session-9): add 2x2 cover-vs-decomposition ablation, fix yd units, and sync honest docs/poster"`
