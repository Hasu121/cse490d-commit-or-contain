---
name: session-auditor
description: Mandatory end-of-session audit template and checklist for writing audits/session_<N>_audit.md with exact terminal outputs, environment checks, anti-leakage checks, warnings, and git metadata.
---

# Session Auditor Skill

At the end of every session `N`, write `audits/session_<N>_audit.md` containing the following sections:

1. **Session Goal & Files Created/Modified**
   - Clear statement of the session objective and list of created or modified tracked files.
2. **Environment & Hardware Check** (required in Session 0 and whenever dependencies change)
   - Python version, key package versions, and PyTorch CUDA availability / GPU device info.
3. **Data & Anti-Leakage Sanity Checks**
   - Confirm no raw data or model artifacts are tracked (`git status`).
   - For modeling/feature sessions, verify strict `match_id`-grouped splits (`70/15/15`, `seed=42`) and zero cross-split match overlap.
4. **Exact Terminal Output**
   - Verbatim command output from session scripts (e.g., competition tags, match counts, skipped IDs, 360-linked event counts, folder size in MB, metric tables).
5. **Warnings, Errors, or Anomalies**
   - Explicitly note any JSON errors, missing tournaments/matches, package version mismatches, or warnings (or state `None`).
6. **Git Status & Commit Hash**
   - Exact `git status` output and the resulting commit hash (or pending commit metadata updated right after committing if applicable).
