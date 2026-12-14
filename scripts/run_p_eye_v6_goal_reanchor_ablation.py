#!/usr/bin/env python3
"""Burned-set goal-conditioned direct-candidate reanchor ablation."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import PreReleaseRescueConfig, _candidate_local_score, _candidate_track_item, frozen_release_for_identity, wrist_track_from_x2
from scripts.run_p_eye_fresh_v4_event_event_tapnext import full_pool
from scripts.run_p_eye_fresh_v5_flight_lifecycle import extend_after_visibility_loss
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def xy(item: dict) -> tuple[float, float]:
    return float(item["center_x_px"]), float(item["center_y_px"])


def direct(item: dict) -> bool:
    return item.get("observation_type") not in {"AMBIGUOUS", "INTERPOLATED"}


def goal_center(box: list[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def first_goal_conflict(identity: dict, release: int, hoop_xyxy: list[float]) -> int | None:
    hoop = goal_center(hoop_xyxy)
    rows = [row for row in identity.get("track") or []
            if release <= int(row["frame_index"]) <= release + 30 and direct(row)]
    rows.sort(key=lambda row: int(row["frame_index"]))
    for index in range(2, len(rows)):
        a, b, c = rows[index - 2:index + 1]
        if int(c["frame_index"]) != int(b["frame_index"]) + 1 or int(b["frame_index"]) != int(a["frame_index"]) + 1:
            continue
        diameter = max(float(b.get("apparent_short_side_px") or 1.0), 1.0)
        da, db, dc = (math.dist(xy(row), hoop) for row in (a, b, c))
        if db - da > 0.15 * diameter and dc - db > 0.15 * diameter:
            return int(b["frame_index"])
    return None


def search_branch(identity: dict, pools: dict, start: int, hoop_xyxy: list[float]) -> tuple[dict[int, object], dict] | None:
    hoop = goal_center(hoop_xyxy)
    selected = {int(row["frame_index"]): row for row in identity.get("track") or [] if direct(row)}
    seed_frames = sorted(frame for frame in selected if frame < start)[-2:]
    if len(seed_frames) < 2:
        return None
    seed = []
    for frame in seed_frames:
        item = selected[frame]
        diameter = max(float(item.get("apparent_short_side_px") or 1.0), 1.0)
        seed.append((frame, *xy(item), diameter, math.dist(xy(item), hoop)))
    states = [(0.0, seed, {}, 0)]
    config = PreReleaseRescueConfig()
    for frame in range(start, min(max(pools), start + 9) + 1):
        next_states = []
        for score, points, items, gap in states:
            if gap < 2:
                next_states.append((score - 0.30, points, dict(items), gap + 1))
            last = points[-1]
            prior = points[-2]
            elapsed = max(last[0] - prior[0], 1)
            horizon = frame - last[0]
            predicted = (last[1] + horizon * (last[1] - prior[1]) / elapsed,
                         last[2] + horizon * (last[2] - prior[2]) / elapsed)
            for candidate in pools.get(frame) or []:
                diameter = max(float(candidate.short_side or last[3]), 1.0)
                radius = max(3.0 * diameter, 12.0 + 8.0 * gap)
                distance = math.hypot(candidate.center_x - predicted[0], candidate.center_y - predicted[1])
                if distance > radius:
                    continue
                candidate_goal = math.hypot(candidate.center_x - hoop[0], candidate.center_y - hoop[1])
                progress = (last[4] - candidate_goal) / diameter
                if progress < -0.25:
                    continue
                evidence, multi = _candidate_local_score(candidate, config)
                agreement = math.exp(-distance / radius)
                increment = 0.50 * agreement + 0.25 * evidence + 0.10 * multi + 0.15 * min(max(progress / 2.0, 0.0), 1.0)
                next_items = dict(items)
                next_items[frame] = candidate
                next_points = [*points, (frame, float(candidate.center_x), float(candidate.center_y), diameter, candidate_goal)]
                next_states.append((score + increment, next_points, next_items, 0))
        next_states.sort(key=lambda state: (len(state[2]), state[0]), reverse=True)
        states = next_states[:12]
        if not states:
            return None
    eligible = []
    start_goal = seed[-1][4]
    for state in states:
        score, points, items, gap = state
        if len(items) < 4:
            continue
        last = points[-1]
        if start_goal - last[4] < 2.0 * np.median([point[3] for point in points]):
            continue
        eligible.append(state)
    if not eligible:
        return None
    score, points, items, gap = max(eligible, key=lambda state: (len(state[2]), state[0]))
    return items, {
        "start_frame": start,
        "end_frame": max(items),
        "direct_candidate_frames": sorted(items),
        "direct_candidate_ids": [items[frame].observation_id for frame in sorted(items)],
        "gap_frames": [frame for frame in range(start, max(items) + 1) if frame not in items],
        "goal_progress_diameters": round((start_goal - points[-1][4]) / max(np.median([point[3] for point in points]), 1.0), 4),
        "branch_score": round(score, 4),
    }


def reanchor(identity: dict, pools: dict, release: int, hoop_xyxy: list[float]) -> tuple[dict, dict]:
    conflict = first_goal_conflict(identity, release, hoop_xyxy)
    if conflict is None:
        return identity, {"status": "PRESERVED_NO_GOAL_CONFLICT"}
    branch = search_branch(identity, pools, conflict, hoop_xyxy)
    if branch is None:
        return identity, {"status": "PRESERVED_NO_COHERENT_DIRECT_BRANCH", "conflict_frame": conflict}
    candidates, detail = branch
    output = copy.deepcopy(identity)
    track = {int(row["frame_index"]): row for row in output.get("track") or [] if int(row["frame_index"]) < conflict}
    for frame, candidate in candidates.items():
        item = _candidate_track_item(candidate)
        item["evidence"].append({"source": "v6_goal_reanchor", "role": "direct_goal_conditioned_candidate_branch",
                                 "tracker_point_used_as_identity": False})
        track[frame] = item
    output["track"] = [track[frame] for frame in sorted(track)]
    output["recovery_v6_goal_reanchor"] = {"status": "REANCHORED", **detail}
    return output, output["recovery_v6_goal_reanchor"]


def flight_intent(identity: dict, release: int | None, hoop_xyxy: list[float] | None) -> dict:
    if release is None or hoop_xyxy is None:
        return {"status": "WITHHELD", "reason": "missing_release_or_goal"}
    hoop = goal_center(hoop_xyxy)
    rows = [row for row in identity.get("track") or []
            if release <= int(row["frame_index"]) <= release + 30 and direct(row)]
    rows.sort(key=lambda row: int(row["frame_index"]))
    if len(rows) < 5:
        return {"status": "WITHHELD", "reason": "insufficient_direct_post_release_frames", "direct_frames": len(rows)}
    start, end = rows[0], rows[-1]
    start_xy, end_xy = xy(start), xy(end)
    diameter = max(float(start.get("apparent_short_side_px") or 1.0), 1.0)
    goal = (hoop[0] - start_xy[0], hoop[1] - start_xy[1])
    motion = (end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])
    goal_dot = goal[0] * motion[0] + goal[1] * motion[1]
    goal_norm = max(math.hypot(*goal) * math.hypot(*motion), 1e-6)
    start_goal = math.dist(start_xy, hoop)
    last_goal = math.dist(end_xy, hoop)
    rise = max((start_xy[1] - xy(row)[1]) / diameter for row in rows)
    rim_arrival = (identity.get("recovery_v5_flight_lifecycle") or {}).get("rim_arrival_frame")
    supported = bool(rim_arrival is not None or (goal_dot > 0 and rise >= 1.0 and last_goal < start_goal))
    return {
        "status": "SUPPORTED" if supported else "WITHHELD",
        "reason": "rim_arrival_or_goal_directed_rising_flight" if supported else "post_release_motion_contradicts_shot_goal",
        "direct_frames": len(rows),
        "goal_alignment_cosine": round(goal_dot / goal_norm, 4),
        "maximum_rise_diameters": round(rise, 4),
        "goal_progress_at_last_diameters": round((start_goal - last_goal) / diameter, 4),
        "rim_arrival_frame": rim_arrival,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--hoop-eval-dir", default="V5_OWLV2_HOOP_ABLATION")
    parser.add_argument("--output-eval-dir", default="V6_GOAL_REANCHOR")
    parser.add_argument("--aggregate-stem", default="V6_GOAL_REANCHOR_ABLATION_V1")
    args = parser.parse_args()
    rows = []
    for case in sorted(path for path in args.benchmark.iterdir() if (path / "eval" / "V5_CROSS_SOURCE" / "RESULT.json").is_file()):
        v5 = case / "eval" / "V5_CROSS_SOURCE"
        out = case / "eval" / args.output_eval_dir
        result = load(v5 / "RESULT.json")
        hoop_identity_path = case / "eval" / args.hoop_eval_dir / "IDENTITY.json"
        identity = load(hoop_identity_path) if hoop_identity_path.is_file() else load(v5 / "IDENTITY.json")
        release = result.get("final_strict_release_frame")
        hoop_payload = load(case / "eval" / args.hoop_eval_dir / "HOOP.json")
        hoop = hoop_payload.get("hoop_xyxy")
        x1 = load(case / "eval" / "A2_BASELINE" / "FIRST_PASS_X1.json")
        x2 = load(case / "eval" / "A2_BASELINE" / "FIRST_PASS_X2_X2_2.json")
        pools = full_pool(x1)
        if release is None or hoop is None:
            changed, detail = identity, {"status": "PRESERVED_MISSING_RELEASE_OR_HOOP"}
        else:
            changed, detail = reanchor(identity, pools, int(release), hoop)
        if detail.get("status") == "REANCHORED":
            _, wrists = wrist_track_from_x2(x2)
            changed, lifecycle, terminal = extend_after_visibility_loss(
                x1, changed, pools, int(result["event_frame"]), max(detail["direct_candidate_frames"]) + 1,
                hoop, wrists, min(int(result["event_frame"]), int(release))
            )
            try:
                decoded, _ = frozen_release_for_identity(changed, x2)
            except (KeyError, TypeError, ValueError):
                decoded = load(v5 / "RELEASE.json")
        else:
            decoded = load(v5 / "RELEASE.json")
        gate = tf_gate(changed, decoded)
        strict = (decoded.get("summary") or {}).get("strict_release_frame")
        intent = flight_intent(changed, strict, hoop)
        eligible_for_a2 = intent["status"] == "SUPPORTED"
        final_status = ("V6_APPLIED" if eligible_for_a2 and gate["status"] == "AVAILABLE" else
                        "WITHHELD_PRE_A2_FLIGHT_INTENT" if not eligible_for_a2 else "WITHHELD_A2_FINAL_GATE")
        row = {"benchmark": case.name, "v5_status": result["status"], "reanchor": detail,
               "strict_release_frame": strict, "flight_intent": intent, "eligible_for_a2": eligible_for_a2,
               "a2_final_gate": gate, "status": final_status, "track_frames": len(changed.get("track") or []),
               "ground_truth_read": False, "production_eligible": False}
        save(out / "IDENTITY.json", changed)
        save(out / "RELEASE.json", decoded)
        save(out / "RESULT.json", row)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    save(args.benchmark.parent / f"{args.aggregate_stem}.json", {
        "schema_version": "P_EYE_V6_GOAL_REANCHOR_ABLATION_V1",
        "scope": "burned eligibility ablation only",
        "tracker_role": "never a direct observation",
        "config": {
            "goal_conflict_window_frames_after_release": 30,
            "goal_conflict_consecutive_direct_frames": 3,
            "goal_conflict_min_retreat_diameters_per_step": 0.15,
            "branch_horizon_frames": 9,
            "branch_max_gap_frames": 2,
            "branch_min_direct_candidates": 4,
            "branch_min_goal_progress_diameters": 2.0,
            "flight_intent_window_frames_after_release": 30,
            "flight_intent_min_direct_frames": 5,
            "flight_intent_min_rise_diameters": 1.0
        },
        "ground_truth_read": False,
        "production_eligible": False,
        "cases": rows,
    })


if __name__ == "__main__":
    main()
