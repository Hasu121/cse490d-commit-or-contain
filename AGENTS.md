# AGENTS.md — CSE490D Commit-or-Contain Project Rules

## Core Research Integrity & Anti-Leakage Rules
1. **Match-Level Grouping Only**: All train/validation/test splits MUST be strictly grouped by `match_id` (`70%` train / `15%` val / `15%` test) with `seed=42`. Never split frames or events from the same match across train and eval sets.
2. **Reproducibility**: Fix `seed=42` across Python (`random`), NumPy, scikit-learn, XGBoost, LightGBM, and PyTorch (CPU & CUDA).
3. **Defensive JSON Parsing**: Wrap ALL StatsBomb JSON file reads and network requests in `try/except` blocks. Validate JSON integrity (`json.loads()`) before saving or processing; log and safely skip corrupted, incomplete, or missing files without crashing.
4. **No Raw Data or Model Checkpoints in Git**: Never commit files under `data/raw/`, `data/processed/*.parquet`, `data/processed/*.pt`, `models/*.pt`, `models/*.pkl`, or `models/*.json`. Verify with `git status` before every commit.
5. **Mandatory Session Audits & Stop Gate**: At the end of every session `N`, write a complete audit report to `audits/session_<N>_audit.md` using the `session-auditor` skill, commit the session's code and audit file, push when requested, and **STOP** for external double-evaluation before proceeding to the next session.
6. **Scope Discipline**: Do not implement future session tasks prematurely (e.g., no feature engineering or modeling during data download sessions).
