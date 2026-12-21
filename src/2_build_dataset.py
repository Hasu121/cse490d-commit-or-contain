"""Session 5 (v2): Strict Presser Attribution, Multi-Horizon Ground-Truth Targets,
Rich 360 Tactical Features, and Enriched PyTorch Geometric Graph Builder.

Reads raw StatsBomb 360 data from data/raw/statsbomb_360/ and generates:
  - data/processed/splits.json       (161 train / 34 val / 35 test, seed=42)
  - results/xt_grid.npy              (train-only 16x12 Karun Singh xT grid)
  - results/xt_grid_summary.json
  - data/processed/engagements.parquet (outfield engagements, strict presser labels, 3s/6s/10s targets)
  - data/processed/graphs.pt           (10-d node features, 6-d edge features, 1-to-1 aligned)
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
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
COS_45_DEG = math.sqrt(2.0) / 2.0

WON_DUEL_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out"}
WON_INTERCEPTION_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out"}
SET_PIECE_PASS_TYPES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}
SET_PIECE_SHOT_TYPES = {"Penalty", "Free Kick", "Corner"}


# ---------------------------------------------------------------------------
# Defensive JSON Loading & Geometry Helpers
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
    """Convert defending-team Pressure frame into attacking-right frame (defended goal at (120, 40))."""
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


def point_to_segment_perp_dist(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float]:
    """Return (perpendicular_distance, projection_t) from (px, py) to segment (x1, y1)->(x2, y2)."""
    vx = x2 - x1
    vy = y2 - y1
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq < 1e-6:
        return (math.hypot(px - x1, py - y1), 0.0)
    t = ((px - x1) * vx + (py - y1) * vy) / seg_len_sq
    proj_x = x1 + t * vx
    proj_y = y1 + t * vy
    return (math.hypot(px - proj_x, py - proj_y), t)


def point_in_goal_corridor(
    px: float,
    py: float,
    bx: float,
    by: float,
    half_width: float = 6.0,
) -> bool:
    perp_dist, t = point_to_segment_perp_dist(px, py, bx, by, DEF_GOAL_X, DEF_GOAL_Y)
    return (0.0 < t <= 1.0) and (perp_dist <= half_width)


# ---------------------------------------------------------------------------
# Step 1: Match-Grouped Split (70 / 15 / 15 stratified by competition, seed=42)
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
# Step 2: Train-Only 16x12 Karun Singh Expected Threat (xT) Grid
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
# Event Stream Helpers (Game State, Ball Carrier, Momentum, Strict Attribution)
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


def compute_chronological_scores(events: list[dict[str, Any]]) -> list[dict[str, int]]:
    """Return list of {team_name: goals_prior_to_event} for every event index."""
    scores: dict[str, int] = {}
    snapshots: list[dict[str, int]] = []
    for ev in events:
        snapshots.append(dict(scores))
        if int(ev.get("period") or 1) >= 5:
            # Penalty shootout goals do not change open-play score state
            continue
        etype = (ev.get("type") or {}).get("name")
        team_name = (ev.get("team") or {}).get("name")
        if not team_name:
            continue
        if etype == "Shot":
            outcome = ((ev.get("shot") or {}).get("outcome") or {}).get("name")
            if outcome == "Goal":
                scores[team_name] = scores.get(team_name, 0) + 1
        elif etype == "Own Goal For":
            scores[team_name] = scores.get(team_name, 0) + 1
    return snapshots


def find_ball_carrier_pos(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
    presser_pos: tuple[float, float],
    att_players_xy: list[tuple[int, float, float]],
) -> tuple[float, float, int]:
    period = events[idx].get("period")
    t0 = ev_times[idx]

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
        if etype_j not in {
            "Carry", "Ball Receipt*", "Pass", "Dribble",
            "Ball Recovery", "Shot", "Dispossessed", "Miscontrol",
        }:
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
        if ref_ball is None or best_dist <= 8.0:
            return (best_xy[0], best_xy[1], best_node)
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


def label_strict_presser_action(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
    presser_id: int | None,
) -> tuple[int, int, int]:
    """Strict Presser-Specific Action Attribution within <= 2.0s AND <= 4 events.

    Returns (action, commit_won, team_other_commit):
      - action = 1 ONLY if the EXACT SAME pressing player (ev.player.id == pressure.player.id)
        executes Duel(Tackle), Dribbled Past, or Foul Committed.
      - team_other_commit = 1 if a DIFFERENT defending teammate executes one of those
        events within the same window.
      - commit_won = 1 if presser won Duel(Tackle), 0 if lost/Dribbled Past/Foul Committed, -1 if Hold.
    """
    period = events[idx].get("period")
    t0 = ev_times[idx]

    presser_commits: list[tuple[str, str | None]] = []
    team_other_commit = 0

    max_j = min(len(events), idx + 5)  # idx+1 .. idx+4 (<= 4 events)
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
            if presser_id is not None and pid_j == presser_id:
                presser_commits.append(item)
            else:
                team_other_commit = 1

    if not presser_commits:
        return (0, -1, team_other_commit)

    for kind, outcome in presser_commits:
        if kind == "Tackle" and outcome in WON_DUEL_OUTCOMES:
            return (1, 1, team_other_commit)
    return (1, 0, team_other_commit)


def compute_epv_after_horizon(
    events: list[dict[str, Any]],
    ev_times: list[float],
    idx: int,
    defending_team: str,
    epv_before: float,
    xt_grid: np.ndarray,
    max_steps: int,
    max_sec: float,
    hard_cap_sec: float,
) -> tuple[float, str]:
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
        if (step > max_steps and dt > max_sec) or dt > hard_cap_sec:
            break

        team_j = (ej.get("team") or {}).get("name")
        etype_j = (ej.get("type") or {}).get("name")

        if team_j != defending_team:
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

            if ej.get("out") is True or (
                etype_j == "Pass" and ((ej.get("pass") or {}).get("outcome") or {}).get("name") == "Out"
            ):
                return (0.0, "turnover")

            ev_loc = get_event_end_or_start_loc(ej)
            if ev_loc is not None:
                last_att_loc = ev_loc
        else:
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


# ---------------------------------------------------------------------------
# Enriched PyTorch Geometric Graph Builder (10-d Node, 6-d Edge)
# ---------------------------------------------------------------------------
def build_pyg_graph_v2(
    nodes_raw: list[tuple[float, float, int, int, int, int]],
    ball_x: float,
    ball_y: float,
    action: int,
    delta_epv_3s: float,
    delta_epv_6s: float,
    delta_epv_10s: float,
    commit_won: int,
    split_id: int,
    eng_idx: int,
    max_edge_dist: float = 40.0,
) -> Data:
    """Build v2 PyG Data object.

    Node features x (10-d float32):
      [x/120, y/80, dist_to_ball/120, dist_to_def_goal/120,
       is_defender, is_presser, is_ball_carrier, is_keeper,
       goal_side_of_ball, dist_to_nearest_opp/40]
    Edge features edge_attr (6-d float32):
      [dx/120, dy/80, dist/120, same_team, angle_cos, angle_sin]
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
    goal_side_of_ball = (xs > ball_x).astype(np.float32)

    # Pairwise geometry (vectorized)
    dx_mat = xs[None, :] - xs[:, None]  # dst - src
    dy_mat = ys[None, :] - ys[:, None]
    dist_mat = np.hypot(dx_mat, dy_mat)

    # Distance to nearest opposite-team player (capped at 40m)
    opp_mask = is_def[:, None] != is_def[None, :]
    opp_dists = np.where(opp_mask, dist_mat, 40.0)
    dist_nearest_opp = np.minimum(opp_dists.min(axis=1), 40.0) if n > 0 else np.zeros(0, dtype=np.float32)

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
            goal_side_of_ball,
            dist_nearest_opp / 40.0,
        ],
        axis=1,
    ).astype(np.float32)

    if n > 1:
        edge_mask = (dist_mat <= max_edge_dist) & (~np.eye(n, dtype=bool))
        src, dst = np.nonzero(edge_mask)
        if src.size == 0:
            src, dst = np.nonzero(~np.eye(n, dtype=bool))
        dx_e = dx_mat[src, dst]
        dy_e = dy_mat[src, dst]
        d_e = dist_mat[src, dst]
        safe_d = np.maximum(d_e, 1e-6)
        same_team = (is_def[src] == is_def[dst]).astype(np.float32)
        angle_cos = (dx_e / safe_d).astype(np.float32)
        angle_sin = (dy_e / safe_d).astype(np.float32)

        edge_index = torch.from_numpy(np.vstack([src, dst]).astype(np.int64))
        edge_attr = torch.from_numpy(
            np.stack(
                [
                    dx_e / PITCH_X,
                    dy_e / PITCH_Y,
                    d_e / PITCH_X,
                    same_team,
                    angle_cos,
                    angle_sin,
                ],
                axis=1,
            ).astype(np.float32)
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float32)

    return Data(
        x=torch.from_numpy(node_feats),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_action=torch.tensor(action, dtype=torch.long),
        y_delta_epv=torch.tensor(delta_epv_6s, dtype=torch.float32),
        y_delta_epv_3s=torch.tensor(delta_epv_3s, dtype=torch.float32),
        y_delta_epv_6s=torch.tensor(delta_epv_6s, dtype=torch.float32),
        y_delta_epv_10s=torch.tensor(delta_epv_10s, dtype=torch.float32),
        y_commit_won=torch.tensor(commit_won, dtype=torch.long),
        split_id=torch.tensor(split_id, dtype=torch.long),
        eng_idx=torch.tensor(eng_idx, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.time()

    # 1. Exact same match-grouped split (161/34/35, seed=42)
    match_meta, match_to_split = build_match_splits()
    train_ids = sorted(mid for mid, sp in match_to_split.items() if sp == "train")
    val_ids = sorted(mid for mid, sp in match_to_split.items() if sp == "val")
    test_ids = sorted(mid for mid, sp in match_to_split.items() if sp == "test")

    print("=" * 80)
    print("STEP 1: MATCH-GROUPED SPLITS (seed=42, stratified by competition)")
    print("=" * 80)
    print(f"Total paired matches: {len(match_meta)} -> train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    overlap = (
        len(set(train_ids) & set(val_ids))
        + len(set(train_ids) & set(test_ids))
        + len(set(val_ids) & set(test_ids))
    )
    print(f"Cross-split match_id overlap: {overlap}")

    # 2. Train-Only 16x12 xT Grid
    print("\n" + "=" * 80)
    print("STEP 2: TRAIN-ONLY 16x12 EXPECTED THREAT (xT) GRID")
    print("=" * 80)
    xt_grid, xt_summary = fit_train_only_xt(train_ids)
    print(
        f"  Fit on {xt_summary['n_train_matches']} train matches | "
        f"own_box={xt_summary['own_box_xt_10_40']:.4f} | mid={xt_summary['midfield_xt_60_40']:.4f} | "
        f"pen_spot={xt_summary['penalty_spot_xt_108_40']:.4f} | max={xt_summary['max_xt']:.4f}"
    )

    # 3. Extract Outfield Engagements, Strict Attribution, Rich Tactical Features & v2 Graphs
    print("\n" + "=" * 80)
    print("STEP 3: EXTRACTING v2 OUTFIELD ENGAGEMENTS, MULTI-HORIZON TARGETS & GRAPHS")
    print("=" * 80)

    rows: list[dict[str, Any]] = []
    graphs: list[Data] = []
    total_candidates = 0
    dropped_gk = 0
    dropped_missing_loc = 0
    dropped_missing_actor = 0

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
        score_snapshots = compute_chronological_scores(events)

        # Identify the two team names in this match for score differential lookup
        match_teams = sorted({(e.get("team") or {}).get("name") for e in events if (e.get("team") or {}).get("name")})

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

            pos_name = (ev.get("position") or {}).get("name")
            defender_role = map_defender_role(pos_name)
            if defender_role == "GK/Other":
                dropped_gk += 1
                continue

            loc = ev.get("location")
            if not loc or len(loc) < 2:
                dropped_missing_loc += 1
                continue

            frame_obj = ts_map[ev_id]
            ff = frame_obj.get("freeze_frame") or []

            actor_loc: list[float] | None = None
            for p in ff:
                if p.get("actor") and p.get("location") and len(p["location"]) >= 2:
                    actor_loc = p["location"]
                    break
            if actor_loc is None:
                dropped_missing_actor += 1
                continue

            # Flip to ATTACKING-RIGHT frame (defended goal at (120, 40))
            presser_x, presser_y = clamp_pitch(*flip_to_attack_right(actor_loc[0], actor_loc[1]))

            def_teammates: list[tuple[float, float]] = []
            def_all: list[tuple[float, float]] = []
            def_non_gk_xs: list[float] = []
            att_all: list[tuple[int, float, float]] = []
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
                    if not is_gk:
                        def_non_gk_xs.append(px)
                    if not is_act:
                        def_teammates.append((px, py))
                else:
                    att_all.append((p_idx, px, py))

            defending_team = (ev.get("team") or {}).get("name", "Unknown")
            opp_teams = [t for t in match_teams if t != defending_team]
            attacking_team = opp_teams[0] if opp_teams else "Unknown"

            # Game state strictly prior to this event
            sc = score_snapshots[idx]
            def_goals = sc.get(defending_team, 0)
            att_goals = sc.get(attacking_team, 0)
            def_score_diff = def_goals - att_goals
            is_leading = int(def_score_diff > 0)
            is_trailing = int(def_score_diff < 0)

            # Ball carrier location in attacking-right frame
            ball_x, ball_y, bc_node_idx = find_ball_carrier_pos(
                events, ev_times, idx, defending_team, (presser_x, presser_y), att_all
            )

            # Base 1v1 & Geometry
            dist_presser_to_ball = math.hypot(presser_x - ball_x, presser_y - ball_y)
            ball_dist_to_def_goal = math.hypot(DEF_GOAL_X - ball_x, DEF_GOAL_Y - ball_y)
            ball_angle_to_def_goal = math.atan2(DEF_GOAL_Y - ball_y, max(DEF_GOAL_X - ball_x, 1e-6))
            ball_dist_to_touchline = min(ball_y, PITCH_Y - ball_y)
            pitch_zone = get_pitch_zone(ball_y)

            # Momentum & Pressing Alignment / Closing Proxy
            prev_dx, prev_dy, prev_speed_proxy, attack_progressing = compute_momentum(
                events, ev_times, idx, defending_team
            )
            presser_goal_side = int(presser_x > ball_x)
            pb_dx = ball_x - presser_x
            pb_dy = ball_y - presser_y
            pb_norm = math.hypot(pb_dx, pb_dy)
            prev_norm = math.hypot(prev_dx, prev_dy)
            if pb_norm > 1e-6 and prev_norm > 1e-6:
                presser_closing_cos = (pb_dx * prev_dx + pb_dy * prev_dy) / (pb_norm * prev_norm)
            else:
                presser_closing_cos = 0.0
            dist_presser_to_goal_line_ray, _ = point_to_segment_perp_dist(
                presser_x, presser_y, ball_x, ball_y, DEF_GOAL_X, DEF_GOAL_Y
            )

            # v1 Cover & 360 Context Features
            n_def_visible = len(def_all)
            n_att_visible = len(att_all)
            num_advantage = n_def_visible - n_att_visible

            goal_side_teammates: list[tuple[float, float, float]] = []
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

            # Attacking options + Passing-Lane Obstruction
            n_open_attackers = 0
            nearest_att_option_dist = 40.0
            n_att_options = 0
            n_blocked_pass_lanes = 0

            for p_idx, ax, ay in att_all:
                if p_idx == bc_node_idx:
                    continue
                n_att_options += 1
                d_ball = math.hypot(ax - ball_x, ay - ball_y)
                if d_ball < nearest_att_option_dist:
                    nearest_att_option_dist = d_ball
                min_def_d = min((math.hypot(ax - dx, ay - dy) for dx, dy in def_all), default=999.0)
                if min_def_d > 5.0:
                    n_open_attackers += 1
                # Check if any defender lies within 2.0m perp distance of ball->attacker segment (0 < t < 1)
                lane_blocked = False
                for dx, dy in def_all:
                    perp_d, t_seg = point_to_segment_perp_dist(dx, dy, ball_x, ball_y, ax, ay)
                    if 0.0 < t_seg < 1.0 and perp_d <= 2.0:
                        lane_blocked = True
                        break
                if lane_blocked:
                    n_blocked_pass_lanes += 1

            frac_blocked_pass_lanes = (
                float(n_blocked_pass_lanes) / float(n_att_options) if n_att_options > 0 else 0.0
            )

            # Defensive Compactness & Line Depth
            if len(def_all) >= 2:
                def_arr = np.asarray(def_all, dtype=np.float64)
                centroid = def_arr.mean(axis=0)
                dists_c = np.hypot(def_arr[:, 0] - centroid[0], def_arr[:, 1] - centroid[1])
                def_compactness_std = float(np.std(dists_c))
            else:
                def_compactness_std = 0.0

            def_line_depth_x = float(max(def_non_gk_xs)) if def_non_gk_xs else float(presser_x)
            presser_ahead_of_line = def_line_depth_x - presser_x

            # Local Numerical Superiority (10m & 15m around ball-carrier)
            local_def_10m = 0
            local_def_15m = 0
            for dx, dy in def_all:
                d_b = math.hypot(dx - ball_x, dy - ball_y)
                if d_b <= 10.0:
                    local_def_10m += 1
                if d_b <= 15.0:
                    local_def_15m += 1

            local_att_10m = 0
            for _, ax, ay in att_all:
                if math.hypot(ax - ball_x, ay - ball_y) <= 10.0:
                    local_att_10m += 1
            if bc_node_idx == -1:
                local_att_10m += 1  # count ball-carrier itself if occluded
            local_num_adv_10m = local_def_10m - local_att_10m

            # Attacker Escape Space: nearest defender inside forward 90-deg cone toward (120, 40)
            goal_vx = DEF_GOAL_X - ball_x
            goal_vy = DEF_GOAL_Y - ball_y
            goal_vnorm = math.hypot(goal_vx, goal_vy)
            att_forward_space = 30.0
            if goal_vnorm > 1e-6:
                gux = goal_vx / goal_vnorm
                guy = goal_vy / goal_vnorm
                for dx, dy in def_all:
                    vx = dx - ball_x
                    vy = dy - ball_y
                    d_v = math.hypot(vx, vy)
                    if d_v < 1e-6:
                        att_forward_space = 0.0
                        break
                    cos_ang = (vx * gux + vy * guy) / d_v
                    if cos_ang >= COS_45_DEG and d_v < att_forward_space:
                        att_forward_space = d_v

            visible_area_sqm = shoelace_area(frame_obj.get("visible_area"))
            cover_density_per_1000sqm = float(n_cover_goal_side) / max(visible_area_sqm / 1000.0, 0.1)

            # Strict Presser Attribution
            player_obj = ev.get("player") or {}
            player_id = int(player_obj.get("id") or -1)
            player_name = str(player_obj.get("name") or "Unknown")

            action, commit_won, team_other_commit = label_strict_presser_action(
                events, ev_times, idx, defending_team, player_id if player_id != -1 else None
            )

            # Multi-Horizon Ground-Truth Outcomes (3s, 6s, 10s)
            epv_before = lookup_xt(xt_grid, ball_x, ball_y)
            epv_after_3s, outcome_reason_3s = compute_epv_after_horizon(
                events, ev_times, idx, defending_team, epv_before, xt_grid,
                max_steps=3, max_sec=3.0, hard_cap_sec=6.0,
            )
            epv_after_6s, outcome_reason_6s = compute_epv_after_horizon(
                events, ev_times, idx, defending_team, epv_before, xt_grid,
                max_steps=5, max_sec=6.0, hard_cap_sec=12.0,
            )
            epv_after_10s, outcome_reason_10s = compute_epv_after_horizon(
                events, ev_times, idx, defending_team, epv_before, xt_grid,
                max_steps=8, max_sec=10.0, hard_cap_sec=18.0,
            )

            delta_epv_3s = epv_after_3s - epv_before
            delta_epv_6s = epv_after_6s - epv_before
            delta_epv_10s = epv_after_10s - epv_before

            # Decomposed 6s categorical outcome flags (mutually exclusive & exhaustive)
            y_turnover = int(outcome_reason_6s == "turnover")
            y_shot = int(outcome_reason_6s == "shot")
            y_foul = int(outcome_reason_6s in {"foul_won", "foul_won_box", "penalty"})
            y_progression = int(outcome_reason_6s in {"progression", "no_change"})

            eng_idx = len(rows)
            rows.append(
                {
                    # Metadata & Game State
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
                    "def_score_diff": int(def_score_diff),
                    "is_leading": is_leading,
                    "is_trailing": is_trailing,
                    "counterpress": int(bool(ev.get("counterpress", False))),
                    # Strict Presser Labels & Multi-Horizon Outcomes
                    "action": action,
                    "team_other_commit": team_other_commit,
                    "commit_won": commit_won,
                    "epv_before": float(epv_before),
                    "epv_after": float(epv_after_6s),
                    "delta_epv": float(delta_epv_6s),
                    "delta_epv_3s": float(delta_epv_3s),
                    "delta_epv_6s": float(delta_epv_6s),
                    "delta_epv_10s": float(delta_epv_10s),
                    "outcome_reason": outcome_reason_6s,
                    "outcome_reason_3s": outcome_reason_3s,
                    "outcome_reason_10s": outcome_reason_10s,
                    "y_turnover": y_turnover,
                    "y_shot": y_shot,
                    "y_foul": y_foul,
                    "y_progression": y_progression,
                    # Base 1v1 & Geometry
                    "ball_x": float(ball_x),
                    "ball_y": float(ball_y),
                    "presser_x": float(presser_x),
                    "presser_y": float(presser_y),
                    "dist_presser_to_ball": float(dist_presser_to_ball),
                    "ball_dist_to_def_goal": float(ball_dist_to_def_goal),
                    "ball_angle_to_def_goal": float(ball_angle_to_def_goal),
                    "ball_dist_to_touchline": float(ball_dist_to_touchline),
                    "pitch_zone": pitch_zone,
                    "presser_goal_side": presser_goal_side,
                    "presser_closing_cos": float(presser_closing_cos),
                    "dist_presser_to_goal_line_ray": float(dist_presser_to_goal_line_ray),
                    # Momentum
                    "prev_dx": float(prev_dx),
                    "prev_dy": float(prev_dy),
                    "prev_speed_proxy": float(prev_speed_proxy),
                    "attack_progressing": int(attack_progressing),
                    # Rich 360 Multi-Player & Cover Context
                    "n_def_visible": int(n_def_visible),
                    "n_att_visible": int(n_att_visible),
                    "num_advantage": int(num_advantage),
                    "n_cover_goal_side": int(n_cover_goal_side),
                    "has_cover_goal_side": int(has_cover_goal_side),
                    "nearest_cover_dist": float(nearest_cover_dist),
                    "nearest_cover_x_diff": float(nearest_cover_x_diff),
                    "cover_in_goal_corridor": int(cover_in_goal_corridor),
                    "n_open_attackers": int(n_open_attackers),
                    "nearest_att_option_dist": float(nearest_att_option_dist),
                    "visible_area_sqm": float(visible_area_sqm),
                    "n_blocked_pass_lanes": int(n_blocked_pass_lanes),
                    "frac_blocked_pass_lanes": float(frac_blocked_pass_lanes),
                    "def_compactness_std": float(def_compactness_std),
                    "def_line_depth_x": float(def_line_depth_x),
                    "presser_ahead_of_line": float(presser_ahead_of_line),
                    "local_def_10m": int(local_def_10m),
                    "local_att_10m": int(local_att_10m),
                    "local_num_adv_10m": int(local_num_adv_10m),
                    "local_def_15m": int(local_def_15m),
                    "att_forward_space": float(att_forward_space),
                    "cover_density_per_1000sqm": float(cover_density_per_1000sqm),
                }
            )

            # Build v2 PyG Graph aligned 1-to-1
            nodes_raw: list[tuple[float, float, int, int, int, int]] = []
            for p_idx, (px, py, is_def, is_act, is_gk) in enumerate(parsed_players):
                is_bc = 1 if p_idx == bc_node_idx else 0
                nodes_raw.append((px, py, is_def, is_act, is_bc, is_gk))
            if bc_node_idx == -1:
                nodes_raw.append((ball_x, ball_y, 0, 0, 1, 0))

            graphs.append(
                build_pyg_graph_v2(
                    nodes_raw=nodes_raw,
                    ball_x=ball_x,
                    ball_y=ball_y,
                    action=action,
                    delta_epv_3s=delta_epv_3s,
                    delta_epv_6s=delta_epv_6s,
                    delta_epv_10s=delta_epv_10s,
                    commit_won=commit_won,
                    split_id=split_id,
                    eng_idx=eng_idx,
                )
            )

    df = pd.DataFrame(rows)
    assert len(df) == len(graphs), "Parquet and graphs.pt must be aligned 1-to-1!"
    assert int((df["y_turnover"] + df["y_shot"] + df["y_foul"] + df["y_progression"]).min()) == 1
    assert int((df["y_turnover"] + df["y_shot"] + df["y_foul"] + df["y_progression"]).max()) == 1

    parquet_path = PROCESSED_DIR / "engagements.parquet"
    graphs_path = PROCESSED_DIR / "graphs.pt"
    df.to_parquet(parquet_path, index=False)
    torch.save(graphs, graphs_path)

    # -----------------------------------------------------------------------
    # Session 5 Audit & Sanity Printouts
    # -----------------------------------------------------------------------
    print(f"Total 360-linked Pressure candidates : {total_candidates:,}")
    print(f"Dropped GK/Other                     : {dropped_gk:,}")
    print(f"Dropped missing location/actor       : {dropped_missing_loc + dropped_missing_actor:,}")
    print(f"Final v2 outfield engagements        : {len(df):,}")

    print("\n--- Split Sizes & Zero-Leakage Check ---")
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        print(f"  {sp:<5}: {sub['match_id'].nunique():>3} matches | {len(sub):>6,} rows ({len(sub)/len(df)*100:5.2f}%)")
    s_tr = set(df.loc[df["split"] == "train", "match_id"].unique())
    s_va = set(df.loc[df["split"] == "val", "match_id"].unique())
    s_te = set(df.loc[df["split"] == "test", "match_id"].unique())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0
    print("  Verified 0 overlapping match_ids across train/val/test.")
    print(f"  Total null cells across all {len(df.columns)} columns: {int(df.isna().sum().sum())}")

    print("\n--- Strict Presser Attribution Audit (vs. v1 19.61%) ---")
    n_strict = int((df["action"] == 1).sum())
    n_other_only = int(((df["action"] == 0) & (df["team_other_commit"] == 1)).sum())
    n_other_total = int((df["team_other_commit"] == 1).sum())
    n_hold = int((df["action"] == 0).sum())
    n_won = int(((df["action"] == 1) & (df["commit_won"] == 1)).sum())
    print(f"  Strict presser Commit (action == 1)        : {n_strict:>6,} ({n_strict/len(df)*100:5.2f}%)  [v1 was 19.61%]")
    print(f"  Other-teammate-only commits (excluded!)    : {n_other_only:>6,} ({n_other_only/len(df)*100:5.2f}%)")
    print(f"  Any team_other_commit == 1                 : {n_other_total:>6,} ({n_other_total/len(df)*100:5.2f}%)")
    print(f"  Strict Hold (action == 0)                  : {n_hold:>6,} ({n_hold/len(df)*100:5.2f}%)")
    print(f"  Strict presser commit_won == 1             : {n_won:>6,} ({n_won/max(n_strict,1)*100:5.2f}% of strict commits)")

    print("\n--- Decomposed 6s Outcome Flags ---")
    for col in ["y_progression", "y_turnover", "y_foul", "y_shot"]:
        cnt = int(df[col].sum())
        print(f"  {col:<15}: {cnt:>6,} ({cnt/len(df)*100:5.2f}%)")

    print("\n--- Multi-Horizon delta_epv Summary (Commit vs. Hold) ---")
    print(f"  {'Horizon':<10} {'Group':<10} {'N':>7} {'Mean':>9} {'Std':>9} {'P05':>9} {'P50':>9} {'P95':>9}")
    for h_lbl, col in [("3s", "delta_epv_3s"), ("6s (main)", "delta_epv_6s"), ("10s", "delta_epv_10s")]:
        for a_val, a_lbl in [(0, "Hold (0)"), (1, "Commit (1)")]:
            s = df.loc[df["action"] == a_val, col]
            qs = np.percentile(s, [5, 50, 95])
            print(
                f"  {h_lbl:<10} {a_lbl:<10} {len(s):>7,} {s.mean():>9.5f} {s.std():>9.5f} "
                f"{qs[0]:>9.5f} {qs[1]:>9.5f} {qs[2]:>9.5f}"
            )

    print("\n--- New Tactical Feature Means (Commit vs. Hold) ---")
    audit_feats = [
        "n_blocked_pass_lanes",
        "frac_blocked_pass_lanes",
        "def_compactness_std",
        "presser_ahead_of_line",
        "local_num_adv_10m",
        "att_forward_space",
        "cover_density_per_1000sqm",
        "presser_closing_cos",
        "def_score_diff",
    ]
    print(f"  {'Feature':<28} {'Hold (0) Mean':>14} {'Commit (1) Mean':>16} {'Diff (C - H)':>14}")
    for feat in audit_feats:
        mh = float(df.loc[df["action"] == 0, feat].mean())
        mc = float(df.loc[df["action"] == 1, feat].mean())
        print(f"  {feat:<28} {mh:>14.4f} {mc:>16.4f} {mc - mh:>+14.4f}")

    # Verify graph tensor dimensions
    g0 = graphs[0]
    parquet_mb = parquet_path.stat().st_size / (1024 * 1024)
    graphs_mb = graphs_path.stat().st_size / (1024 * 1024)
    elapsed = time.time() - t_start

    print("\n--- Output Artifacts & Graph Dimensions ---")
    print(f"  data/processed/engagements.parquet : {parquet_mb:.2f} MB ({len(df):,} rows x {len(df.columns)} cols)")
    print(f"  data/processed/graphs.pt           : {graphs_mb:.2f} MB ({len(graphs):,} graphs | x={tuple(g0.x.shape)}, edge_attr={tuple(g0.edge_attr.shape)})")
    print(f"  Total runtime                      : {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
