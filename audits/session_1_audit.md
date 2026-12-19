# Session 1 Audit — StatsBomb 360 Data Download & Integrity Verification

## 1. Session Goal & Files Created
- **Goal**: Download the primary local StatsBomb 360 open dataset (matches, events, and 360 freeze-frames) for the 4 target international tournaments (`UEFA Euro 2020`, `FIFA World Cup 2022`, `Women's World Cup 2023`, `UEFA Euro 2024`), validate JSON integrity, audit 360-linked event counts, and confirm raw data is excluded from Git.
- **Files Created**:
  - `src/1_download_data.py`
  - `audits/session_1_audit.md`
- **Scope Verification**: No feature engineering, labeling, or ML modeling code was created in Session 1.

## 2. Data & Anti-Leakage Sanity Checks
- **`.gitignore` Verification**: Confirmed `.gitignore` excludes `data/raw/`, `data/processed/*.parquet`, `data/processed/*.pt`, `models/*.pt`, `models/*.pkl`, and `models/*.json`.
- **Git Raw-Data Exclusion**: `git status --ignored -s` confirms `!! data/` is ignored and zero files inside `data/raw/` are staged or untracked.
- **JSON Integrity**: All 465 downloaded JSON files (`competitions.json`, 4 match-list JSONs, 230 event JSONs, 230 three-sixty JSONs) passed `json.loads()` validation before saving and re-parsed cleanly during the pairing audit.
- **Idempotency**: `src/1_download_data.py` skips existing files with size > 10 bytes and uses atomic `.tmp` writes.

## 3. Exact Terminal Output (`python src/1_download_data.py`)
```text
========================================================================
360-ENABLED COMPETITIONS FOUND (12 total)
========================================================================
[SKIPPED]  1. Bundesliga | season=2023/2024 (comp_id=9, season_id=281)
[SKIPPED]  African Cup of Nations | season=2023 (comp_id=1267, season_id=107)
[SELECTED] FIFA World Cup | season=2022 (comp_id=43, season_id=106)
[SKIPPED]  La Liga | season=2020/2021 (comp_id=11, season_id=90)
[SKIPPED]  Ligue 1 | season=2022/2023 (comp_id=7, season_id=235)
[SKIPPED]  Ligue 1 | season=2021/2022 (comp_id=7, season_id=108)
[SKIPPED]  Major League Soccer | season=2023 (comp_id=44, season_id=107)
[SELECTED] UEFA Euro | season=2024 (comp_id=55, season_id=282)
[SELECTED] UEFA Euro | season=2020 (comp_id=55, season_id=43)
[SKIPPED]  UEFA Women's Euro | season=2025 (comp_id=53, season_id=315)
[SKIPPED]  UEFA Women's Euro | season=2022 (comp_id=53, season_id=106)
[SELECTED] Women's World Cup | season=2023 (comp_id=72, season_id=107)

========================================================================
DOWNLOADING MATCH LISTS FOR 4 SELECTED COMPETITIONS
========================================================================
  FIFA World Cup 2022: 64 matches (downloaded)
  UEFA Euro 2024: 51 matches (downloaded)
  UEFA Euro 2020: 51 matches (downloaded)
  Women's World Cup 2023: 64 matches (downloaded)
Total unique listed matches across selected competitions: 230

========================================================================
DOWNLOADING EVENTS & 360 FREEZE-FRAMES (max_workers=12)
========================================================================
Events     -> downloaded: 230, cached: 0, error: 0
ThreeSixty -> downloaded: 230, cached: 0, error: 0

========================================================================
INTEGRITY AUDIT & 360-LINKED EVENT COUNTS
========================================================================
Total listed matches      : 230
Total valid paired matches: 230
Total skipped/missing     : 0
Skipped/missing match IDs : None

Events linked to a non-empty 360 freeze_frame:
  Event Type                Count
  -------------------- ----------
  Pressure                 63,550
  Duel                     13,985
  Foul Committed            5,121
  Interception              4,662
  Carry                   172,573
  Pass                    201,497
  -------------------- ----------
  All 360-linked events    734,809

Total disk size of data/raw/statsbomb_360/: 2360.15 MB
Completed in 65.0s with zero unhandled errors.
```

## 4. Warnings, Errors, or Anomalies
- **None.**
- All 4 target 360-enabled competitions matched cleanly.
- 0 HTTP errors, 0 JSON parse errors, 0 skipped/missing matches (`230 / 230` valid paired matches).

## 5. Git Status & Commit Metadata
Pre-commit `git status`:
```text
On branch main
Untracked files:
  (use "git add <file>..." to include in what will be committed)
	src/

nothing added to commit but untracked files present (use "git add" to track)
```
- **Parent Commit (Session 0)**: `5fae11e83a9b7ec000f3b4dfe6c4ad510db40347`
- **Target Commit Message**: `feat(session-1): add StatsBomb 360 parallel downloader and data audit`
- **Push Target**: `origin main`
