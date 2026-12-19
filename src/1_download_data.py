"""Session 1: Parallel StatsBomb 360 open-data downloader and integrity auditor.

Downloads match metadata, event JSONs, and 360 freeze-frame JSONs for the
4 primary StatsBomb 360-enabled international tournaments:
  - UEFA Euro 2020
  - FIFA World Cup 2022
  - Women's World Cup 2023
  - UEFA Euro 2024
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"
DATA_ROOT = Path("data/raw/statsbomb_360")
MATCHES_DIR = DATA_ROOT / "matches"
EVENTS_DIR = DATA_ROOT / "events"
THREE_SIXTY_DIR = DATA_ROOT / "three-sixty"

MAX_WORKERS = 12
REQUEST_TIMEOUT = 30
MIN_EXISTING_BYTES = 10

TARGET_COMPETITIONS: set[tuple[str, str]] = {
    ("UEFA Euro", "2020"),
    ("FIFA World Cup", "2022"),
    ("Women's World Cup", "2023"),
    ("UEFA Euro", "2024"),
}

TARGET_EVENT_TYPES: list[str] = [
    "Pressure",
    "Duel",
    "Foul Committed",
    "Interception",
    "Carry",
    "Pass",
]


def build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=MAX_WORKERS, pool_maxsize=MAX_WORKERS)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_and_validate_json(
    session: requests.Session,
    url: str,
    dest_path: Path,
) -> tuple[str, Any | None, str | None]:
    """Download a JSON file if not already cached (>10 bytes), validate with json.loads(), and save.

    Returns (status, parsed_json_or_none, error_message_or_none)
    where status is one of: 'cached', 'downloaded', 'error'.
    """
    if dest_path.exists() and dest_path.stat().st_size > MIN_EXISTING_BYTES:
        return ("cached", None, None)

    try:
        resp = session.get(url, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return ("error", None, f"HTTP {resp.status_code} for {url}")
        raw_text = resp.text
        parsed = json.loads(raw_text)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp_path.write_text(raw_text, encoding="utf-8")
        tmp_path.replace(dest_path)
        return ("downloaded", parsed, None)
    except (requests.RequestException, json.JSONDecodeError, OSError) as exc:
        return ("error", None, f"{type(exc).__name__}: {exc}")


def safe_load_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        raw_text = path.read_text(encoding="utf-8")
        return (json.loads(raw_text), None)
    except (OSError, json.JSONDecodeError) as exc:
        return (None, f"{type(exc).__name__}: {exc}")


def download_match_pair(
    session: requests.Session,
    match_id: int,
) -> dict[str, Any]:
    """Download both events/{match_id}.json and three-sixty/{match_id}.json."""
    event_url = f"{BASE_URL}/events/{match_id}.json"
    ts_url = f"{BASE_URL}/three-sixty/{match_id}.json"

    event_path = EVENTS_DIR / f"{match_id}.json"
    ts_path = THREE_SIXTY_DIR / f"{match_id}.json"

    ev_status, _, ev_err = download_and_validate_json(session, event_url, event_path)
    ts_status, _, ts_err = download_and_validate_json(session, ts_url, ts_path)

    return {
        "match_id": match_id,
        "event_status": ev_status,
        "event_err": ev_err,
        "ts_status": ts_status,
        "ts_err": ts_err,
    }


def compute_dir_size_mb(root: Path) -> float:
    total_bytes = 0
    if not root.exists():
        return 0.0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total_bytes += p.stat().st_size
            except OSError:
                continue
    return total_bytes / (1024 * 1024)


def main() -> int:
    start_time = time.time()
    for d in (DATA_ROOT, MATCHES_DIR, EVENTS_DIR, THREE_SIXTY_DIR):
        d.mkdir(parents=True, exist_ok=True)

    session = build_session()

    # 1. Fetch competitions.json
    comp_url = f"{BASE_URL}/competitions.json"
    comp_path = DATA_ROOT / "competitions.json"
    status, _, err = download_and_validate_json(session, comp_url, comp_path)
    if status == "error":
        print(f"[FATAL] Could not download competitions.json: {err}")
        return 1

    competitions, load_err = safe_load_json(comp_path)
    if load_err or not isinstance(competitions, list):
        print(f"[FATAL] Could not parse competitions.json: {load_err}")
        return 1

    # 2. Identify all 360-enabled competitions and filter to the 4 targets
    comps_360 = [c for c in competitions if c.get("match_available_360") is not None]
    selected_comps: list[dict[str, Any]] = []
    matched_keys: set[tuple[str, str]] = set()

    print("=" * 72)
    print(f"360-ENABLED COMPETITIONS FOUND ({len(comps_360)} total)")
    print("=" * 72)
    for c in comps_360:
        comp_name = str(c.get("competition_name", "")).strip()
        season_name = str(c.get("season_name", "")).strip()
        comp_id = c.get("competition_id")
        season_id = c.get("season_id")
        key = (comp_name, season_name)
        if key in TARGET_COMPETITIONS:
            tag = "[SELECTED]"
            selected_comps.append(c)
            matched_keys.add(key)
        else:
            tag = "[SKIPPED] "
        print(f"{tag} {comp_name} | season={season_name} (comp_id={comp_id}, season_id={season_id})")

    missing_targets = TARGET_COMPETITIONS - matched_keys
    if missing_targets:
        print(f"[WARNING] Unmatched target competitions: {sorted(missing_targets)}")

    # 3. Download match lists for selected competitions
    print("\n" + "=" * 72)
    print(f"DOWNLOADING MATCH LISTS FOR {len(selected_comps)} SELECTED COMPETITIONS")
    print("=" * 72)
    match_records: list[tuple[int, str, str]] = []
    seen_match_ids: set[int] = set()

    for c in selected_comps:
        comp_id = c["competition_id"]
        season_id = c["season_id"]
        comp_name = c["competition_name"]
        season_name = c["season_name"]

        m_url = f"{BASE_URL}/matches/{comp_id}/{season_id}.json"
        m_path = MATCHES_DIR / f"{comp_id}_{season_id}.json"
        m_status, _, m_err = download_and_validate_json(session, m_url, m_path)
        if m_status == "error":
            print(f"[WARNING] Failed to fetch match list for {comp_name} {season_name}: {m_err}")
            continue

        matches_data, m_load_err = safe_load_json(m_path)
        if m_load_err or not isinstance(matches_data, list):
            print(f"[WARNING] Failed to parse match list {m_path}: {m_load_err}")
            continue

        count_added = 0
        for m in matches_data:
            mid = m.get("match_id")
            if mid is not None and mid not in seen_match_ids:
                seen_match_ids.add(int(mid))
                match_records.append((int(mid), comp_name, season_name))
                count_added += 1
        print(f"  {comp_name} {season_name}: {count_added} matches ({m_status})")

    match_records.sort(key=lambda x: x[0])
    total_listed_matches = len(match_records)
    print(f"Total unique listed matches across selected competitions: {total_listed_matches}")

    # 4. Parallel download of event and 360 JSONs
    print("\n" + "=" * 72)
    print(f"DOWNLOADING EVENTS & 360 FREEZE-FRAMES (max_workers={MAX_WORKERS})")
    print("=" * 72)
    download_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_match_pair, session, mid): (mid, comp_name, season_name)
            for mid, comp_name, season_name in match_records
        }
        for fut in as_completed(futures):
            mid, comp_name, season_name = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:  # defensive catch for any unexpected worker error
                res = {
                    "match_id": mid,
                    "event_status": "error",
                    "event_err": f"Worker exception: {exc}",
                    "ts_status": "error",
                    "ts_err": f"Worker exception: {exc}",
                }
            res["competition"] = f"{comp_name} {season_name}"
            download_results.append(res)

    download_results.sort(key=lambda r: r["match_id"])

    ev_counts = Counter(r["event_status"] for r in download_results)
    ts_counts = Counter(r["ts_status"] for r in download_results)
    print(
        f"Events     -> downloaded: {ev_counts['downloaded']}, "
        f"cached: {ev_counts['cached']}, error: {ev_counts['error']}"
    )
    print(
        f"ThreeSixty -> downloaded: {ts_counts['downloaded']}, "
        f"cached: {ts_counts['cached']}, error: {ts_counts['error']}"
    )

    # 5. Audit paired integrity & count 360-linked events
    print("\n" + "=" * 72)
    print("INTEGRITY AUDIT & 360-LINKED EVENT COUNTS")
    print("=" * 72)
    valid_paired_matches: list[int] = []
    skipped_matches: list[tuple[int, str, str]] = []
    linked_event_counts: Counter[str] = Counter()
    total_linked_events_all_types = 0

    for r in download_results:
        mid = r["match_id"]
        comp_label = r["competition"]
        reasons: list[str] = []
        if r["event_status"] == "error":
            reasons.append(f"events={r['event_err']}")
        if r["ts_status"] == "error":
            reasons.append(f"three-sixty={r['ts_err']}")
        if reasons:
            skipped_matches.append((mid, comp_label, "; ".join(reasons)))
            continue

        ev_path = EVENTS_DIR / f"{mid}.json"
        ts_path = THREE_SIXTY_DIR / f"{mid}.json"

        events_data, ev_load_err = safe_load_json(ev_path)
        ts_data, ts_load_err = safe_load_json(ts_path)
        if ev_load_err or not isinstance(events_data, list):
            skipped_matches.append((mid, comp_label, f"events parse error: {ev_load_err}"))
            continue
        if ts_load_err or not isinstance(ts_data, list):
            skipped_matches.append((mid, comp_label, f"three-sixty parse error: {ts_load_err}"))
            continue

        valid_paired_matches.append(mid)

        non_empty_uuids: set[str] = set()
        for frame in ts_data:
            if not isinstance(frame, dict):
                continue
            euuid = frame.get("event_uuid")
            ff = frame.get("freeze_frame")
            if euuid and isinstance(ff, list) and len(ff) > 0:
                non_empty_uuids.add(euuid)

        for ev in events_data:
            if not isinstance(ev, dict):
                continue
            ev_id = ev.get("id")
            if ev_id in non_empty_uuids:
                total_linked_events_all_types += 1
                ev_type = (ev.get("type") or {}).get("name")
                if ev_type in TARGET_EVENT_TYPES:
                    linked_event_counts[ev_type] += 1

    print(f"Total listed matches      : {total_listed_matches}")
    print(f"Total valid paired matches: {len(valid_paired_matches)}")
    print(f"Total skipped/missing     : {len(skipped_matches)}")
    if skipped_matches:
        print("Skipped/missing match IDs :")
        for mid, comp_label, reason in skipped_matches:
            print(f"  - {mid} ({comp_label}): {reason}")
    else:
        print("Skipped/missing match IDs : None")

    print("\nEvents linked to a non-empty 360 freeze_frame:")
    print(f"  {'Event Type':<20} {'Count':>10}")
    print(f"  {'-' * 20} {'-' * 10}")
    for etype in TARGET_EVENT_TYPES:
        print(f"  {etype:<20} {linked_event_counts[etype]:>10,}")
    print(f"  {'-' * 20} {'-' * 10}")
    print(f"  {'All 360-linked events':<20} {total_linked_events_all_types:>10,}")

    size_mb = compute_dir_size_mb(DATA_ROOT)
    elapsed = time.time() - start_time
    print(f"\nTotal disk size of {DATA_ROOT.as_posix()}/: {size_mb:.2f} MB")
    print(f"Completed in {elapsed:.1f}s with zero unhandled errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
