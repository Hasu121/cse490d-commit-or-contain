"""Session 2: Ground-Truth Labeling, Train-Only 16x12 xT/EPV Target,
Tabular Spatial+Cover Feature Engineering, and PyTorch Geometric Graph Builder.

Reads raw StatsBomb 360 data from data/raw/statsbomb_360/ and generates:
  - data/processed/splits.json
  - results/xt_grid.npy
  - results/xt_grid_summary.json
  - data/processed/engagements.parquet
  - data/processed/graphs.pt
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

RAW_ROOT = Path("data/raw/statsbomb_360")
MATCHES_DIR = RAW_ROOT / "matches"
EVENTS_DIR = RAW_ROOT / "events"
THREE_SIXTY_DIR = RAW_ROOT / "three-sixty"

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

PITCH_X = 120.0
PITCH_Y = 80.0
DEF_GOAL_X = 120.0
DEF_GOAL_Y = 40.0

XT_NX = 16
XT_NY = 12

SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}

WON_DUEL_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out"}
WON_INTERCEPTION_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out"}
SET_PIECE_PASS_TYPES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}
SET_PIECE_SHOT_TYPES = {"Penalty", "Free Kick", "Corner"}

COVER_FEATURE_COLS = [
    "n_def_visible",
    "n_att_visible",
    "num_advantage",
    "n_cover_goal_side",
    "nearest_cover_dist",
    "has_cover_goal_side",
    "nearest_cover_x_diff",
    "cover_in_goal_corridor",
    "n_open_attackers",
    "nearest_att_option_dist",
    "visible_area_sqm",
]


# ---------------------------------------------------------------------------
# Defensive JSON Loading & Helpers
# ---------------------------------------------------------------------------
def safe_load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARNING] Failed to load {path}: {type(exc).__name__}: {exc}")
        return None


def parse_timestamp_sec(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        parts = ts.split(":")
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    except (ValueError, IndexError):
        return 0.0


def flip_to_attack_right(x: float, y: float) -> tuple[float, float]:
    """Convert defending-team Pressure frame into attacking-right frame.

    Attacking team attacks toward (120, 40), which is the goal defended
    by the pressing team.
    """
    return (PITCH_X - float(x), PITCH_Y - float(y))


def clamp_pitch(x: float, y: float) -> tuple[float, float]:
    return (min(max(float(x), 0.0), PITCH_X), min(max(float(y), 0.0), PITCH_Y))


def pos_to_xt_bin(x: float, y: float) -> tuple[int, int]:
    cx, cy = clamp_pitch(x, y)
    bx = min(int(cx / PITCH_X * XT_NX), XT_NX - 1)
    by = min(int(cy / PITCH_Y * XT_NY), XT_NY - 1)
    return (by, bx)


def map_defender_role(pos_name: str | None) -> str:
    if not pos_name:
        return "GK/Other"
    p = pos_name.strip()
    if p in {"Center Back", "Left Center Back", "Right Center Back"}:
        return "CB"
    if p in {"Left Back", "Right Back", "Left Wing Back", "Right Wing Back"}:
        return "FB/WB"
    if p in {"Center Defensive Midfield", "Left Defensive Midfield", "Right Defensive Midfield"}:
        return "CDM"
    if p in {
        "Center Midfield",
        "Left Center Midfield",
        "Right Center Midfield",
        "Left Midfield",
        "Right Midfield",
        "Center Attacking Midfield",
        "Left Attacking Midfield",
        "Right Attacking Midfield",
    }:
        return "CM/AM"
    if p in {
        "Center Forward",
        "Left Center Forward",
        "Right Center Forward",
        "Left Wing",
        "Right Wing",
        "Secondary Striker",
        "Striker",
    }:
        return "ATT"
    return "GK/Other"


def get_pitch_zone(y: float) -> str:
    if 30.0 <= y <= 50.0:
        return "central"
    if 18.0 <= y <= 62.0:
        return "half_space"
    return "wide"


def shoelace_area(flat_coords: list[float] | None) -> float:
    if not flat_coords or len(flat_coords) < 6:
        return 0.0
    n = len(flat_coords) // 2
    xs = np.asarray(flat_coords[0 : 2 * n : 2], dtype=np.float64)
    ys = np.asarray(flat_coords[1 : 2 * n : 2], dtype=np.float64)
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def point_in_goal_corridor(
    px: float,
    py: float,
    bx: float,
    by: float,
    half_width: float = 6.0,
) -> bool:
    """True if defender (px, py) lies between ball (bx, by) and defended goal (120, 40)
    within perpendicular corridor half_width (meters)."""
    vx = DEF_GOAL_X - bx
    vy = DEF_GOAL_Y - by
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq < 1e-6:
        return False
    wx = px - bx
    wy = py - by
    t = (wx * vx + wy * vy) / seg_len_sq
    if t <= 0.0 or t > 1.0:
        return False
    proj_x = bx + t * vx
    proj_y = by + t * vy
    perp_dist = math.hypot(px - proj_x, py - proj_y)
    return perp_dist <= half_width


# ---------------------------------------------------------------------------
# Step 1: Match-Grouped Split (70 / 15 / 15 stratified by competition)
# ---------------------------------------------------------------------------
def build_match_splits() -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    match_meta: dict[int, dict[str, Any]] = {}
    for mfile in sorted(MATCHES_DIR.glob("*.json")):
        matches = safe_load_json(mfile)
        if not isinstance(matches, list):
            continue
        for m in matches:
            mid = m.get("match_id")
            if mid is None:
                continue
            mid = int(mid)
            if not (EVENTS_DIR / f"{mid}.json").exists():
                continue
            if not (THREE_SIXTY_DIR / f"{mid}.json").exists():
                continue
            comp = (m.get("competition") or {}).get("competition_name", "Unknown")
            season = (m.get("season") or {}).get("season_name", "Unknown")
            match_meta[mid] = {
                "match_id": mid,
                "competition": str(comp),
                "season": str(season),
                "comp_season": f"{comp} {season}",
            }

    match_ids = sorted(match_meta.keys())
    strat_labels = [match_meta[mid]["comp_season"] for mid in match_ids]

    train_ids, temp_ids, _, temp_labels = train_test_split(
        match_ids,
        strat_labels,
        test_size=0.30,
        stratify=strat_labels,
        random_state=SEED,
    )
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        stratify=temp_labels,
        random_state=SEED,
    )

    train_ids = sorted(train_ids)
    val_ids = sorted(val_ids)
    test_ids = sorted(test_ids)

    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0

    match_to_split: dict[int, str] = {}
    for mid in train_ids:
        match_to_split[mid] = "train"
    for mid in val_ids:
        match_to_split[mid] = "val"
    for mid in test_ids:
        match_to_split[mid] = "test"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "seed": SEED,
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "match_to_split": {str(k): v for k, v in match_to_split.items()},
        "match_metadata": {str(k): v for k, v in match_meta.items()},
    }
    (PROCESSED_DIR / "splits.json").write_text(
        json.dumps(split_payload, indent=2),
        encoding="utf-8",
    )
    return match_meta, match_to_split


# ---------------------------------------------------------------------------
# Step 3: Train-Only 16x12 Karun Singh Expected Threat (xT) Grid
# ---------------------------------------------------------------------------
def fit_train_only_xt(train_match_ids: list[int]) -> tuple[np.ndarray, dict[str, Any]]:
    shot_counts = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    shot_xg_sum = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    move_counts = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    trans_counts = np.zeros((XT_NY, XT_NX, XT_NY, XT_NX), dtype=np.float64)

    n_passes = 0
    n_carries = 0
    n_shots = 0

    for mid in train_match_ids:
        events = safe_load_json(EVENTS_DIR / f"{mid}.json")
        if not isinstance(events, list):
            continue
        for ev in events:
            if not isinstance(ev, dict):
                continue
            loc = ev.get("location")
            if not loc or len(loc) < 2:
                continue
            etype = (ev.get("type") or {}).get("name")
            sy, sx = pos_to_xt_bin(loc[0], loc[1])

            if etype == "Shot":
                shot_obj = ev.get("shot") or {}
                stype = (shot_obj.get("type") or {}).get("name")
                if stype in SET_PIECE_SHOT_TYPES:
                    continue
                xg = float(shot_obj.get("statsbomb_xg") or 0.0)
                shot_counts[sy, sx] += 1.0
                shot_xg_sum[sy, sx] += xg
                n_shots += 1
            elif etype == "Pass":
                pass_obj = ev.get("pass") or {}
                ptype = (pass_obj.get("type") or {}).get("name")
                if ptype in SET_PIECE_PASS_TYPES:
                    continue
                move_counts[sy, sx] += 1.0
                n_passes += 1
                if pass_obj.get("outcome") is None:
                    end_loc = pass_obj.get("end_location")
                    if end_loc and len(end_loc) >= 2:
                        ey, ex = pos_to_xt_bin(end_loc[0], end_loc[1])
                        trans_counts[sy, sx, ey, ex] += 1.0
            elif etype == "Carry":
                carry_obj = ev.get("carry") or {}
                end_loc = carry_obj.get("end_location")
                if not end_loc or len(end_loc) < 2:
                    continue
                move_counts[sy, sx] += 1.0
                n_carries += 1
                ey, ex = pos_to_xt_bin(end_loc[0], end_loc[1])
                trans_counts[sy, sx, ey, ex] += 1.0

    total_counts = shot_counts + move_counts
    safe_total = np.where(total_counts > 0, total_counts, 1.0)
    p_shot = shot_counts / safe_total
    p_move = move_counts / safe_total
    g_val = np.where(shot_counts > 0, shot_xg_sum / np.where(shot_counts > 0, shot_counts, 1.0), 0.0)

    safe_move = np.where(move_counts > 0, move_counts, 1.0)[:, :, None, None]
    T = trans_counts / safe_move

    xt = np.zeros((XT_NY, XT_NX), dtype=np.float64)
    n_iter = 0
    max_diff = 0.0
    for it in range(1, 51):
        # Expected value of moving from (y, x)
        move_val = np.tensordot(T, xt, axes=([2, 3], [0, 1]))
        xt_next = p_shot * g_val + p_move * move_val
        max_diff = float(np.max(np.abs(xt_next - xt)))
        xt = xt_next
        n_iter = it
        if max_diff < 1e-5:
            break

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "xt_grid.npy", xt)

    own_box_by, own_box_bx = pos_to_xt_bin(10.0, 40.0)
    mid_by, mid_bx = pos_to_xt_bin(60.0, 40.0)
    corner_by, corner_bx = pos_to_xt_bin(116.0, 4.0)
    pen_by, pen_bx = pos_to_xt_bin(108.0, 40.0)

    summary = {
        "n_train_matches": len(train_match_ids),
        "n_passes": n_passes,
        "n_carries": n_carries,
        "n_shots": n_shots,
        "iterations": n_iter,
        "final_max_diff": round(max_diff, 8),
        "min_xt": float(np.min(xt)),
        "max_xt": float(np.max(xt)),
        "own_box_xt_10_40": float(xt[own_box_by, own_box_bx]),
        "midfield_xt_60_40": float(xt[mid_by, mid_bx]),
        "attacking_corner_xt_116_4": float(xt[corner_by, corner_bx]),
        "penalty_spot_xt_108_40": float(xt[pen_by, pen_bx]),
    }
    (RESULTS_DIR / "xt_grid_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return xt, summary


def lookup_xt(xt_grid: np.ndarray, x: float, y: float) -> float:
    by, bx = pos_to_xt_bin(x, y)
    return float(xt_grid[by, bx])


# ---------------------------------------------------------------------------
# Step 4-6: Per-Match Engagement Extraction, Features, Labels & Graphs
# ---------------------------------------------------------------------------
def get_event_end_or_start_loc(ev: dict[str, Any]) -> tuple[float, float] | None:
    etype = (ev.get("type") or {}).get("name")
    if etype == "Pass":
        end_loc = (ev.get("pass") or {}).get("end_location")
        if end_loc and len(end_loc) >= 2:
            return (float(end_loc[0]), float(end_loc[1]))
    elif etype == "Carry":
        end_loc = (ev.get("carry") or {}).get("end_location")
        if end_loc and len(end_loc) >= 2:
            return (float(end_loc[0]), float(end_loc[1]))
    loc = ev.get("location")
    if loc and len(loc) >= 2:
        return (float(loc[0]), float(loc[1]))
    return None


def find_ball_carrier_pos(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
    presser_pos: tuple[float, float],
    att_players_xy: list[tuple[int, float, float]],
) -> tuple[float, float, int]:
    """Locate the attacking ball-carrier in attacking-right coordinates.

    Returns (ball_x, ball_y, matched_att_node_idx_or_minus1).
    """
    period = events[idx].get("period")
    t0 = ev_times[idx]

    # Search nearby attacking event (within 1.5s, +/-3 events) for reference ball position
    ref_ball: tuple[float, float] | None = None
    best_dt = 999.0
    for offset in (0, -1, 1, -2, 2, -3, 3):
        j = idx + offset
        if j < 0 or j >= len(events) or j == idx:
            continue
        ej = events[j]
        if ej.get("period") != period:
            continue
        dt = abs(ev_times[j] - t0)
        if dt > 1.5:
            continue
        team_j = (ej.get("team") or {}).get("name")
        if team_j == defending_team:
            continue
        etype_j = (ej.get("type") or {}).get("name")
        if etype_j not in {"Carry", "Ball Receipt*", "Pass", "Dribble", "Ball Recovery", "Shot", "Dispossessed", "Miscontrol"}:
            continue
        loc_j = ej.get("location")
        if loc_j and len(loc_j) >= 2 and dt < best_dt:
            best_dt = dt
            ref_ball = clamp_pitch(loc_j[0], loc_j[1])

    anchor = ref_ball if ref_ball is not None else presser_pos

    if att_players_xy:
        best_node = -1
        best_dist = 999.0
        best_xy = anchor
        for node_idx, ax, ay in att_players_xy:
            d = math.hypot(ax - anchor[0], ay - anchor[1])
            if d < best_dist:
                best_dist = d
                best_node = node_idx
                best_xy = (ax, ay)
        # If reference attacking event is close to the visible attacker, snap to that player node
        if ref_ball is None or best_dist <= 8.0:
            return (best_xy[0], best_xy[1], best_node)
        # Otherwise ball-carrier was likely occluded; use ref_ball and append a node
        return (ref_ball[0], ref_ball[1], -1)

    if ref_ball is not None:
        return (ref_ball[0], ref_ball[1], -1)
    return (presser_pos[0], presser_pos[1], -1)


def compute_momentum(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
) -> tuple[float, float, float, int]:
    """Approximated momentum from immediately preceding attacking Carry or Pass within 3.0s."""
    period = events[idx].get("period")
    t0 = ev_times[idx]
    for j in range(idx - 1, max(-1, idx - 12), -1):
        ej = events[j]
        if ej.get("period") != period:
            break
        dt = t0 - ev_times[j]
        if dt > 3.0:
            break
        team_j = (ej.get("team") or {}).get("name")
        if team_j == defending_team:
            continue
        etype_j = (ej.get("type") or {}).get("name")
        if etype_j in {"Carry", "Pass"}:
            start_loc = ej.get("location")
            end_loc = (
                (ej.get("carry") or {}).get("end_location")
                if etype_j == "Carry"
                else (ej.get("pass") or {}).get("end_location")
            )
            if start_loc and end_loc and len(start_loc) >= 2 and len(end_loc) >= 2:
                dx = float(end_loc[0]) - float(start_loc[0])
                dy = float(end_loc[1]) - float(start_loc[1])
                dur = float(ej.get("duration") or 0.0)
                denom = max(dur if dur > 0.1 else dt, 0.25)
                speed_proxy = math.hypot(dx, dy) / denom
                return (dx, dy, speed_proxy, int(dx > 0.0))
    return (0.0, 0.0, 0.0, 0)


def label_action_and_commit_won(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
    presser_id: int | None,
) -> tuple[int, int]:
    """Look ahead <= 2.0s AND <= 4 events in same period for Commit vs Hold."""
    period = events[idx].get("period")
    t0 = ev_times[idx]

    presser_commits: list[tuple[str, str | None]] = []
    team_commits: list[tuple[str, str | None]] = []

    max_j = min(len(events), idx + 5)  # up to 4 events ahead: idx+1 .. idx+4
    for j in range(idx + 1, max_j):
        ej = events[j]
        if ej.get("period") != period:
            break
        if ev_times[j] - t0 > 2.0:
            break
        team_j = (ej.get("team") or {}).get("name")
        if team_j != defending_team:
            continue
        etype_j = (ej.get("type") or {}).get("name")
        pid_j = (ej.get("player") or {}).get("id")

        item: tuple[str, str | None] | None = None
        if etype_j == "Duel":
            duel_obj = ej.get("duel") or {}
            if (duel_obj.get("type") or {}).get("name") == "Tackle":
                outcome = (duel_obj.get("outcome") or {}).get("name")
                item = ("Tackle", outcome)
        elif etype_j == "Dribbled Past":
            item = ("Dribbled Past", None)
        elif etype_j == "Foul Committed":
            item = ("Foul Committed", None)

        if item is not None:
            team_commits.append(item)
            if presser_id is not None and pid_j == presser_id:
                presser_commits.append(item)

    chosen = presser_commits if presser_commits else team_commits
    if not chosen:
        return (0, -1)

    # Commit = 1. Determine commit_won:
    # 1 if a Tackle Duel had a winning outcome; 0 if Duel lost, Dribbled Past, or Foul Committed.
    for kind, outcome in chosen:
        if kind == "Tackle" and outcome in WON_DUEL_OUTCOMES:
            return (1, 1)
    return (1, 0)


def compute_epv_after(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
    epv_before: float,
    xt_grid: np.ndarray,
) -> tuple[float, str]:
    """Look ahead in the same period up to <= 5 events OR <= 6.0 seconds."""
    period = events[idx].get("period")
    t0 = ev_times[idx]
    last_att_loc: tuple[float, float] | None = None

    j = idx + 1
    while j < len(events):
        ej = events[j]
        if ej.get("period") != period:
            break
        dt = ev_times[j] - t0
        step = j - idx
        # Include while (step <= 5 OR dt <= 6.0), with a safety cap at 12.0s for stoppages
        if (step > 5 and dt > 6.0) or dt > 12.0:
            break

        team_j = (ej.get("team") or {}).get("name")
        etype_j = (ej.get("type") or {}).get("name")

        if team_j != defending_team:
            # Attacking team events
            if etype_j == "Shot":
                loc = ej.get("location")
                shot_xg = float((ej.get("shot") or {}).get("statsbomb_xg") or 0.0)
                shot_xt = lookup_xt(xt_grid, loc[0], loc[1]) if (loc and len(loc) >= 2) else 0.0
                return (max(shot_xt, shot_xg), "shot")

            if etype_j == "Foul Won":
                fw = ej.get("foul_won") or {}
                if fw.get("penalty"):
                    return (0.76, "penalty")
                loc = ej.get("location")
                if loc and len(loc) >= 2:
                    fx, fy = clamp_pitch(loc[0], loc[1])
                    if fx >= 90.0:
                        return (min(1.0, lookup_xt(xt_grid, fx, fy) * 1.1), "foul_won_box")
                    return (min(1.0, lookup_xt(xt_grid, fx, fy) * 1.1), "foul_won")

            # Ball out of play by attacking team
            if ej.get("out") is True or (
                etype_j == "Pass" and ((ej.get("pass") or {}).get("outcome") or {}).get("name") == "Out"
            ):
                return (0.0, "turnover")

            ev_loc = get_event_end_or_start_loc(ej)
            if ev_loc is not None:
                last_att_loc = ev_loc
        else:
            # Defending team events
            if etype_j == "Foul Committed":
                fc = ej.get("foul_committed") or {}
                if fc.get("penalty"):
                    return (0.76, "penalty")

            if etype_j == "Ball Recovery":
                br = ej.get("ball_recovery") or {}
                if not br.get("recovery_failure"):
                    return (0.0, "turnover")
            elif etype_j == "Interception":
                inter_out = ((ej.get("interception") or {}).get("outcome") or {}).get("name")
                if inter_out is None or inter_out in WON_INTERCEPTION_OUTCOMES:
                    return (0.0, "turnover")
            elif etype_j == "Duel":
                duel_obj = ej.get("duel") or {}
                if (duel_obj.get("type") or {}).get("name") == "Tackle":
                    if (duel_obj.get("outcome") or {}).get("name") in WON_DUEL_OUTCOMES:
                        return (0.0, "turnover")
            elif etype_j == "Clearance":
                return (0.0, "turnover")

        j += 1

    if last_att_loc is not None:
        return (lookup_xt(xt_grid, last_att_loc[0], last_att_loc[1]), "progression")
    return (epv_before, "no_change")


def build_pyg_graph(
    nodes_raw: list[tuple[float, float, int, int, int, int]],
    ball_x: float,
    ball_y: float,
    action: int,
    delta_epv: float,
    commit_won: int,
    split_id: int,
    eng_idx: int,
    max_edge_dist: float = 40.0,
) -> Data:
    """Build a PyTorch Geometric Data graph for a single 360 freeze-frame.

    nodes_raw entries: (x, y, is_defender, is_presser, is_ball_carrier, is_keeper)
    Node features x: [x/120, y/80, dist_to_ball/120, dist_to_def_goal/120,
                      is_defender, is_presser, is_ball_carrier, is_keeper]
    Edge features edge_attr: [dx/120, dy/80, dist/120, same_team]
    """
    n = len(nodes_raw)
    arr = np.asarray(nodes_raw, dtype=np.float32)  # [N, 6]
    xs = arr[:, 0]
    ys = arr[:, 1]
    is_def = arr[:, 2]
    is_presser = arr[:, 3]
    is_bc = arr[:, 4]
    is_gk = arr[:, 5]

    dist_ball = np.hypot(xs - ball_x, ys - ball_y)
    dist_goal = np.hypot(DEF_GOAL_X - xs, DEF_GOAL_Y - ys)

    node_feats = np.stack(
        [
            xs / PITCH_X,
            ys / PITCH_Y,
            dist_ball / PITCH_X,
            dist_goal / PITCH_X,
            is_def,
            is_presser,
            is_bc,
            is_gk,
        ],
        axis=1,
    ).astype(np.float32)

    if n > 1:
        dx = xs[None, :] - xs[:, None]  # dst - src
        dy = ys[None, :] - ys[:, None]
        dist = np.hypot(dx, dy)
        mask = (dist <= max_edge_dist) & (~np.eye(n, dtype=bool))
        src, dst = np.nonzero(mask)
        if src.size == 0:
            # Fallback to fully connected without self-loops if all nodes > 40m apart
            src, dst = np.nonzero(~np.eye(n, dtype=bool))
        same_team = (is_def[src] == is_def[dst]).astype(np.float32)
        edge_index = torch.from_numpy(np.vstack([src, dst]).astype(np.int64))
        edge_attr = torch.from_numpy(
            np.stack(
                [
                    dx[src, dst] / PITCH_X,
                    dy[src, dst] / PITCH_Y,
                    dist[src, dst] / PITCH_X,
                    same_team,
                ],
                axis=1,
            ).astype(np.float32)
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 4), dtype=torch.float32)

    return Data(
        x=torch.from_numpy(node_feats),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_action=torch.tensor(action, dtype=torch.long),
        y_delta_epv=torch.tensor(delta_epv, dtype=torch.float32),
        y_commit_won=torch.tensor(commit_won, dtype=torch.long),
        split_id=torch.tensor(split_id, dtype=torch.long),
        eng_idx=torch.tensor(eng_idx, dtype=torch.long),
    )


def main() -> int:
    t_start = time.time()

    # 1. Strict match-grouped split
    match_meta, match_to_split = build_match_splits()
    train_ids = sorted(mid for mid, sp in match_to_split.items() if sp == "train")
    val_ids = sorted(mid for mid, sp in match_to_split.items() if sp == "val")
    test_ids = sorted(mid for mid, sp in match_to_split.items() if sp == "test")

    print("=" * 76)
    print("STEP 1: MATCH-GROUPED SPLITS (seed=42, stratified by competition)")
    print("=" * 76)
    print(f"Total paired matches: {len(match_meta)}")
    print(f"  train: {len(train_ids)} matches")
    print(f"  val  : {len(val_ids)} matches")
    print(f"  test : {len(test_ids)} matches")
    overlap = (
        len(set(train_ids) & set(val_ids))
        + len(set(train_ids) & set(test_ids))
        + len(set(val_ids) & set(test_ids))
    )
    print(f"  Cross-split match_id overlap: {overlap}")

    # 2. Fit Train-Only 16x12 xT Grid
    print("\n" + "=" * 76)
    print("STEP 2: TRAIN-ONLY 16x12 EXPECTED THREAT (xT) GRID")
    print("=" * 76)
    xt_grid, xt_summary = fit_train_only_xt(train_ids)
    for k, v in xt_summary.items():
        if isinstance(v, float):
            print(f"  {k:<28}: {v:.6f}")
        else:
            print(f"  {k:<28}: {v}")

    # 3. Extract engagements, features, labels, and PyG graphs
    print("\n" + "=" * 76)
    print("STEP 3: EXTRACTING ENGAGEMENTS, FEATURES & 360 GRAPHS")
    print("=" * 76)

    rows: list[dict[str, Any]] = []
    graphs: list[Data] = []
    dropped_missing_loc = 0
    dropped_missing_actor = 0
    total_candidates = 0

    for mid in sorted(match_meta.keys()):
        events = safe_load_json(EVENTS_DIR / f"{mid}.json")
        ts_list = safe_load_json(THREE_SIXTY_DIR / f"{mid}.json")
        if not isinstance(events, list) or not isinstance(ts_list, list):
            continue

        ts_map: dict[str, dict[str, Any]] = {}
        for f in ts_list:
            if isinstance(f, dict) and f.get("event_uuid"):
                ff = f.get("freeze_frame")
                if isinstance(ff, list) and len(ff) > 0:
                    ts_map[f["event_uuid"]] = f

        ev_times = [parse_timestamp_sec(e.get("timestamp")) for e in events]
        meta = match_meta[mid]
        split_name = match_to_split[mid]
        split_id = SPLIT_TO_ID[split_name]

        for idx, ev in enumerate(events):
            if (ev.get("type") or {}).get("name") != "Pressure":
                continue
            ev_id = ev.get("id")
            if ev_id not in ts_map:
                continue
            total_candidates += 1

            loc = ev.get("location")
            if not loc or len(loc) < 2:
                dropped_missing_loc += 1
                continue

            frame_obj = ts_map[ev_id]
            ff = frame_obj.get("freeze_frame") or []

            # Find actor in freeze frame
            actor_loc: list[float] | None = None
            for p in ff:
                if p.get("actor") and p.get("location") and len(p["location"]) >= 2:
                    actor_loc = p["location"]
                    break
            if actor_loc is None:
                dropped_missing_actor += 1
                continue

            # Flip Pressure event coordinates into ATTACKING-RIGHT frame
            presser_x, presser_y = clamp_pitch(*flip_to_attack_right(actor_loc[0], actor_loc[1]))

            # Transform all visible players in freeze_frame
            # Store: (x, y, is_defender, is_presser, is_keeper)
            def_teammates: list[tuple[float, float]] = []
            def_all: list[tuple[float, float]] = []
            att_all: list[tuple[int, float, float]] = []  # (idx_in_parsed, x, y)
            parsed_players: list[tuple[float, float, int, int, int]] = []

            for p in ff:
                ploc = p.get("location")
                if not ploc or len(ploc) < 2:
                    continue
                px, py = clamp_pitch(*flip_to_attack_right(ploc[0], ploc[1]))
                is_def = 1 if p.get("teammate") else 0
                is_act = 1 if p.get("actor") else 0
                is_gk = 1 if p.get("keeper") else 0
                p_idx = len(parsed_players)
                parsed_players.append((px, py, is_def, is_act, is_gk))
                if is_def:
                    def_all.append((px, py))
                    if not is_act:
                        def_teammates.append((px, py))
                else:
                    att_all.append((p_idx, px, py))

            defending_team = (ev.get("team") or {}).get("name", "Unknown")

            # Locate ball-carrier in attacking-right frame
            ball_x, ball_y, bc_node_idx = find_ball_carrier_pos(
                events, ev_times, idx, defending_team, (presser_x, presser_y), att_all
            )

            # Core geometry
            dist_presser_to_ball = math.hypot(presser_x - ball_x, presser_y - ball_y)
            ball_dist_to_def_goal = math.hypot(DEF_GOAL_X - ball_x, DEF_GOAL_Y - ball_y)
            ball_angle_to_def_goal = math.atan2(DEF_GOAL_Y - ball_y, max(DEF_GOAL_X - ball_x, 1e-6))
            ball_dist_to_touchline = min(ball_y, PITCH_Y - ball_y)
            pitch_zone = get_pitch_zone(ball_y)

            # Teammate Cover & Graph Context Features
            n_def_visible = len(def_all)
            n_att_visible = len(att_all)
            num_advantage = n_def_visible - n_att_visible

            goal_side_teammates: list[tuple[float, float, float]] = []  # (dist_to_presser, tx, ty)
            n_cover_goal_side = 0
            cover_in_goal_corridor = 0

            for tx, ty in def_teammates:
                d_presser = math.hypot(tx - presser_x, ty - presser_y)
                if tx > presser_x:
                    goal_side_teammates.append((d_presser, tx, ty))
                    if d_presser <= 25.0:
                        n_cover_goal_side += 1
                if point_in_goal_corridor(tx, ty, ball_x, ball_y, half_width=6.0):
                    cover_in_goal_corridor += 1

            if goal_side_teammates:
                goal_side_teammates.sort(key=lambda t: t[0])
                nearest_cover_dist = goal_side_teammates[0][0]
                nearest_cover_x_diff = goal_side_teammates[0][1] - presser_x
                has_cover_goal_side = 1
            else:
                nearest_cover_dist = 40.0
                nearest_cover_x_diff = 0.0
                has_cover_goal_side = 0

            # Attacking options excluding ball-carrier
            n_open_attackers = 0
            nearest_att_option_dist = 40.0
            for p_idx, ax, ay in att_all:
                if p_idx == bc_node_idx:
                    continue
                d_ball = math.hypot(ax - ball_x, ay - ball_y)
                if d_ball < nearest_att_option_dist:
                    nearest_att_option_dist = d_ball
                min_def_d = min((math.hypot(ax - dx, ay - dy) for dx, dy in def_all), default=999.0)
                if min_def_d > 5.0:
                    n_open_attackers += 1

            visible_area_sqm = shoelace_area(frame_obj.get("visible_area"))

            # Momentum from preceding attacking Carry/Pass within 3.0s
            prev_dx, prev_dy, prev_speed_proxy, attack_progressing = compute_momentum(
                events, ev_times, idx, defending_team
            )

            # Ground-truth Action & Outcome
            player_obj = ev.get("player") or {}
            player_id = int(player_obj.get("id") or -1)
            player_name = str(player_obj.get("name") or "Unknown")
            pos_name = (ev.get("position") or {}).get("name")
            defender_role = map_defender_role(pos_name)

            action, commit_won = label_action_and_commit_won(
                events, ev_times, idx, defending_team, player_id if player_id != -1 else None
            )
            epv_before = lookup_xt(xt_grid, ball_x, ball_y)
            epv_after, outcome_reason = compute_epv_after(
                events, ev_times, idx, defending_team, epv_before, xt_grid
            )
            delta_epv = epv_after - epv_before

            eng_idx = len(rows)
            rows.append(
                {
                    "match_id": mid,
                    "competition": meta["competition"],
                    "season": meta["season"],
                    "split": split_name,
                    "event_id": ev_id,
                    "player_id": player_id,
                    "player_name": player_name,
                    "team_name": defending_team,
                    "defender_role": defender_role,
                    "period": int(ev.get("period") or 1),
                    "minute": int(ev.get("minute") or 0),
                    "counterpress": int(bool(ev.get("counterpress", False))),
                    "action": action,
                    "commit_won": commit_won,
                    "epv_before": float(epv_before),
                    "epv_after": float(epv_after),
                    "delta_epv": float(delta_epv),
                    "outcome_reason": outcome_reason,
                    # Core geometry
                    "ball_x": float(ball_x),
                    "ball_y": float(ball_y),
                    "presser_x": float(presser_x),
                    "presser_y": float(presser_y),
                    "dist_presser_to_ball": float(dist_presser_to_ball),
                    "ball_dist_to_def_goal": float(ball_dist_to_def_goal),
                    "ball_angle_to_def_goal": float(ball_angle_to_def_goal),
                    "ball_dist_to_touchline": float(ball_dist_to_touchline),
                    "pitch_zone": pitch_zone,
                    # Teammate Cover & Graph Context Features
                    "n_def_visible": int(n_def_visible),
                    "n_att_visible": int(n_att_visible),
                    "num_advantage": int(num_advantage),
                    "n_cover_goal_side": int(n_cover_goal_side),
                    "nearest_cover_dist": float(nearest_cover_dist),
                    "has_cover_goal_side": int(has_cover_goal_side),
                    "nearest_cover_x_diff": float(nearest_cover_x_diff),
                    "cover_in_goal_corridor": int(cover_in_goal_corridor),
                    "n_open_attackers": int(n_open_attackers),
                    "nearest_att_option_dist": float(nearest_att_option_dist),
                    "visible_area_sqm": float(visible_area_sqm),
                    # Momentum
                    "prev_dx": float(prev_dx),
                    "prev_dy": float(prev_dy),
                    "prev_speed_proxy": float(prev_speed_proxy),
                    "attack_progressing": int(attack_progressing),
                }
            )

            # Build PyG Graph aligned 1-to-1 with row eng_idx
            nodes_raw: list[tuple[float, float, int, int, int, int]] = []
            for p_idx, (px, py, is_def, is_act, is_gk) in enumerate(parsed_players):
                is_bc = 1 if p_idx == bc_node_idx else 0
                nodes_raw.append((px, py, is_def, is_act, is_bc, is_gk))
            if bc_node_idx == -1:
                nodes_raw.append((ball_x, ball_y, 0, 0, 1, 0))

            graphs.append(
                build_pyg_graph(
                    nodes_raw=nodes_raw,
                    ball_x=ball_x,
                    ball_y=ball_y,
                    action=action,
                    delta_epv=delta_epv,
                    commit_won=commit_won,
                    split_id=split_id,
                    eng_idx=eng_idx,
                )
            )

    df = pd.DataFrame(rows)
    assert len(df) == len(graphs), "Parquet and graphs.pt must be aligned 1-to-1!"

    parquet_path = PROCESSED_DIR / "engagements.parquet"
    graphs_path = PROCESSED_DIR / "graphs.pt"
    df.to_parquet(parquet_path, index=False)
    torch.save(graphs, graphs_path)

    # -----------------------------------------------------------------------
    # Sanity Printouts & Audit
    # -----------------------------------------------------------------------
    print(f"Total 360-linked Pressure candidates : {total_candidates:,}")
    print(f"Dropped (missing location)           : {dropped_missing_loc:,}")
    print(f"Dropped (missing actor in 360 frame) : {dropped_missing_actor:,}")
    print(f"Final engagements retained           : {len(df):,}")

    print("\n--- Split Row & Match Counts ---")
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        print(f"  {sp:<5}: {sub['match_id'].nunique():>3} matches | {len(sub):>6,} rows ({len(sub)/len(df)*100:5.2f}%)")

    # Verify zero overlap in parquet itself
    s_tr = set(df.loc[df["split"] == "train", "match_id"].unique())
    s_va = set(df.loc[df["split"] == "val", "match_id"].unique())
    s_te = set(df.loc[df["split"] == "test", "match_id"].unique())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0
    print("  Verified 0 overlapping match_ids in engagements.parquet.")

    print("\n--- Action Class Balance ---")
    act_counts = df["action"].value_counts().sort_index()
    for a_val, cnt in act_counts.items():
        lbl = "Commit (1)" if a_val == 1 else "Hold   (0)"
        print(f"  {lbl}: {cnt:>6,} ({cnt / len(df) * 100:5.2f}%)")

    print("\n--- Commit Won Breakdown (action == 1 only) ---")
    cw = df.loc[df["action"] == 1, "commit_won"].value_counts().sort_index()
    n_commit = int((df["action"] == 1).sum())
    for val, cnt in cw.items():
        lbl = "Won  (1)" if val == 1 else "Lost (0)"
        print(f"  {lbl}: {cnt:>6,} ({cnt / max(n_commit, 1) * 100:5.2f}%)")

    print("\n--- Outcome Reason Breakdown ---")
    for reason, cnt in df["outcome_reason"].value_counts().items():
        print(f"  {reason:<15}: {cnt:>6,} ({cnt / len(df) * 100:5.2f}%)")

    print("\n--- delta_epv Distribution by Action ---")
    print(f"  {'Group':<12} {'N':>7} {'Mean':>9} {'Std':>9} {'P01':>9} {'P05':>9} {'P50':>9} {'P95':>9} {'P99':>9}")
    for a_val, lbl in [(0, "Hold (0)"), (1, "Commit (1)")]:
        s = df.loc[df["action"] == a_val, "delta_epv"]
        qs = np.percentile(s, [1, 5, 50, 95, 99])
        print(
            f"  {lbl:<12} {len(s):>7,} {s.mean():>9.5f} {s.std():>9.5f} "
            f"{qs[0]:>9.5f} {qs[1]:>9.5f} {qs[2]:>9.5f} {qs[3]:>9.5f} {qs[4]:>9.5f}"
        )

    print("\n--- delta_epv Distribution by Defender Role ---")
    print(f"  {'Role':<10} {'N':>7} {'Commit%':>8} {'Mean':>9} {'Std':>9} {'P01':>9} {'P05':>9} {'P50':>9} {'P95':>9} {'P99':>9}")
    for role in ["CB", "FB/WB", "CDM", "CM/AM", "ATT", "GK/Other"]:
        sub = df[df["defender_role"] == role]
        if len(sub) == 0:
            continue
        s = sub["delta_epv"]
        qs = np.percentile(s, [1, 5, 50, 95, 99])
        c_rate = sub["action"].mean() * 100.0
        print(
            f"  {role:<10} {len(sub):>7,} {c_rate:>7.2f}% {s.mean():>9.5f} {s.std():>9.5f} "
            f"{qs[0]:>9.5f} {qs[1]:>9.5f} {qs[2]:>9.5f} {qs[3]:>9.5f} {qs[4]:>9.5f}"
        )

    print("\n--- 5 Sample Engagements (Coordinate Orientation Check) ---")
    sample_cols = [
        "match_id",
        "defender_role",
        "ball_x",
        "presser_x",
        "n_cover_goal_side",
        "nearest_cover_x_diff",
        "action",
        "delta_epv",
        "outcome_reason",
    ]
    sample_df = df[sample_cols].iloc[[0, 100, 1000, 5000, 10000]].copy()
    print(sample_df.to_string(index=True))

    print("\n--- Null Counts ---")
    total_nulls = int(df.isna().sum().sum())
    print(f"  Total null cells across all {len(df.columns)} columns: {total_nulls}")
    if total_nulls > 0:
        print(df.isna().sum()[df.isna().sum() > 0])

    parquet_mb = parquet_path.stat().st_size / (1024 * 1024)
    graphs_mb = graphs_path.stat().st_size / (1024 * 1024)
    elapsed = time.time() - t_start

    print("\n--- Output File Sizes & Runtime ---")
    print(f"  data/processed/engagements.parquet : {parquet_mb:.2f} MB ({len(df):,} rows x {len(df.columns)} cols)")
    print(f"  data/processed/graphs.pt           : {graphs_mb:.2f} MB ({len(graphs):,} graphs)")
    print(f"  results/xt_grid.npy                : {xt_grid.shape} (saved)")
    print(f"  Total runtime                      : {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
