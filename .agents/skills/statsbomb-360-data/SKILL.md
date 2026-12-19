---
name: statsbomb-360-data
description: Guidelines for downloading, validating, labeling, and engineering features from StatsBomb 360 open data for the Commit-or-Contain defensive decision-making project.
---

# StatsBomb 360 Data Skill

## Target Competitions (4 Primary 360-Enabled Tournaments)
Select ONLY competitions where `match_available_360` is not null and match these 4 tournaments from `https://raw.githubusercontent.com/hudl/open-data/master/data/competitions.json`:
1. **UEFA Euro 2020** (`UEFA Euro`, season `2020`)
2. **FIFA World Cup 2022** (`FIFA World Cup`, season `2022`)
3. **Women's World Cup 2023** (`Women's World Cup`, season `2023`)
4. **UEFA Euro 2024** (`UEFA Euro`, season `2024`)

## Local Storage & Integrity Rules
- Store raw JSONs under:
  - `data/raw/statsbomb_360/matches/`
  - `data/raw/statsbomb_360/events/`
  - `data/raw/statsbomb_360/three-sixty/`
- Always wrap HTTP requests and `json.loads()` / `json.load()` calls in `try/except`.
- Validate downloaded payloads with `json.loads()` before writing to disk.
- Support idempotent re-runs by skipping existing files with size > 10 bytes.

## Action Labeling: Pressure-Anchored Commit vs. Hold
- Anchor defensive decision states on StatsBomb `Pressure` events paired with a non-empty 360 `freeze_frame`.
- Define binary defensive action `A in {0: Hold/Contain, 1: Commit/Tackle}` using subsequent defensive intervention events (e.g., `Duel` tackle, `Foul Committed`, `Interception`, or ball-recovery challenge) within the decision window, while ensuring strict temporal ordering and zero lookahead into features.

## Outcome Target: `delta_epv` (16x12 xT + Shot xG)
- Compute possession value change `delta_epv` over a fixed post-decision horizon using:
  - A **16x12 Expected Threat (xT)** pitch grid for non-shot progression.
  - StatsBomb **shot xG** (`shot.statsbomb_xg`) when a shot occurs in the evaluation window.
- Positive `delta_epv` represents attacking threat gained (bad for defender); negative `delta_epv` represents threat suppressed / possession won (good for defender).

## Spatial, Cover, Role & Momentum Features (120x80 Attacking-Right)
- Standardize all coordinates onto the StatsBomb **120x80** pitch oriented **attacking left-to-right** (ball carrier attacks toward `x = 120`, `y = 40`).
- **Spatial & Cover Features** (from 360 `freeze_frame`):
  - Distance/angle from ball carrier to goal, pressing defender distance/angle, distance to nearest covering defender, number of goal-side defenders behind the ball, defensive line depth, passing lane density, and visible-area geometry.
- **Role Features**:
  - Pressing defender tactical position/role (e.g., CB vs. FB vs. DM/CM/Winger), attacker position/role.
- **Momentum & Context Features**:
  - Recent ball carrier carry/pass velocity or progression into the frame, match minute, score differential, and possession duration.
