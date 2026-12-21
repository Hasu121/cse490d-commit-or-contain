# Session 8 Audit — Official BRACU CSE490D Poster Generation (Vector EDA Plots, LaTeX Poster & Overleaf Bundle)

## 1. Session Goal & Files Created/Modified
- **Goal**: Extract the official BRAC University CSE490D poster template (`researchposter.cls`), generate poster-native vector EDA PDF plots matching `sample_plots.py` (`cmr10`, `WIDTH=10.8 in`, `accent=#006F94`, `second=#C2500C`), compute exact Table 1 summary stats from `data/processed/engagements.parquet`, populate `poster/poster.tex` with verified Session 0–7 metrics, and package a self-contained Overleaf upload bundle (`poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip`).
- **Files Created / Modified (Tracked)**:
  - `src/6_generate_poster_assets.py` (created)
  - `poster/poster.tex` (populated with verified Session 0–7 results, `textscale=0.90`)
  - `poster/researchposter.cls` (from official template)
  - `poster/bracu_logo.pdf` (from official template)
  - `poster/figures/eda_pitch_map.pdf` (`46.0 KB`, vector PDF, visually verified)
  - `poster/figures/eda_cover_outcome.pdf` (`20.2 KB`, vector PDF, visually verified)
  - `poster/figures/sample_plots.py`, `poster/figures/shot_map.pdf`, `poster/figures/goals_by_distance.pdf` (original template files preserved)
  - `poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip` (`170.9 KB`, Overleaf-ready bundle)
  - `.gitignore` (added LaTeX build artifacts `*.aux, *.log, *.out, *.bbl, *.blg`)
  - `audits/session_8_audit.md` (created)

## 2. Verification & Quality Checks
- **Poster Typography & Visual Inspection**: Both `eda_pitch_map.pdf` and `eda_cover_outcome.pdf` were rendered to scratch PNG previews and visually inspected; `cmr10` mathtext formatting (`$< 0$`, `$\geq +1$`, `$\Delta\mathrm{EPV}_{6\mathrm{s}}$`) was verified clean with zero glyph issues or text overlap.
- **LaTeX Integrity Check (`poster/poster.tex`)**:
  - Abstract word count: **`74` words** (strictly `< 80` words).
  - Balanced environments: **`24` `\begin` / `24` `\end`**.
  - All 4 cited keys (`vaep`, `defcon`, `umemoto`, `backfour`) matched to IEEE `\bibitem` entries.
  - Teammate names kept as bracket placeholders (`[Teammate 2]`, `[Teammate 3]`, `[Teammate 4]`).
- **Local `pdflatex` Check**: `pdflatex` is not installed on local Windows PATH; therefore `poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip` (`170.9 KB`, containing `poster.tex`, `researchposter.cls`, `bracu_logo.pdf`, `figures/eda_pitch_map.pdf`, and `figures/eda_cover_outcome.pdf`) was packaged for direct 1-click Overleaf compilation.
- **Git Raw/Model Exclusion**: Confirmed `data/raw/`, `data/processed/*.parquet`, `data/processed/graphs.pt`, `models/`, `catboost_info/`, and LaTeX aux/log files are ignored.

## 3. Exact Terminal Output (`python src/6_generate_poster_assets.py` & Validation)
```text
==================================================================================
POSTER TABLE 1 SUMMARY STATISTICS (n = 63,515 outfield engagements)
==================================================================================
  Feature                          Mean       SD      Min      Max   Missing
  ---------------------------- -------- -------- -------- -------- ---------
  Ball dist. to goal (m)          63.30    26.41     2.70   125.76      0.0%
  Presser-to-ball dist. (m)        3.46     2.69     0.06    96.30      0.0%
  Goal-side cover count            2.86     1.79     0.00    10.00      0.0%
  Local 10m num. adv.              0.36     1.23    -7.00     7.00      0.0%
  Blocked pass-lane frac.          0.61     0.26     0.00     1.00      0.0%

--- Poster Vector PDF Verification ---
  poster/figures/eda_pitch_map.pdf         |   46.0 KB
  poster/figures/eda_cover_outcome.pdf     |   20.2 KB

Abstract word count: 74 (limit < 80)
Environments balanced: 24 begin / 24 end
Citations verified: ['backfour', 'defcon', 'umemoto', 'vaep'] subset of ['backfour', 'defcon', 'umemoto', 'vaep']

Created Overleaf ZIP: poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip (170.9 KB)
  poster.tex                           12.0 KB
  researchposter.cls                   26.0 KB
  bracu_logo.pdf                      111.9 KB
  figures/eda_pitch_map.pdf            46.0 KB
  figures/eda_cover_outcome.pdf        20.2 KB
```

## 4. Warnings, Errors, or Notes
- `pdflatex` is not installed locally; upload `poster/CSE490D_Commit_or_Contain_Poster_Overleaf.zip` directly to Overleaf (New Project -> Upload Project) to compile `poster.pdf` and replace `[Teammate 2–4]` with actual teammate names.
- All numeric metrics in `poster/poster.tex` match `results/metrics.json`, `results/final_validation_metrics.json`, and `data/processed/engagements.parquet` verbatim.

## 5. Git Status & Commit Metadata
- **Parent Commit (Session 7)**: `1850519`
- **Target Commit Message**: `feat(session-8): build official BRACU CSE490D LaTeX poster, vector EDA plots, and Overleaf bundle`
- **Push Target**: `origin main`
