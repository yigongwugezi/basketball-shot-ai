#!/usr/bin/env python3
"""Recover missing event anchors with a short RTMPose dual-wrist window."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import PreReleaseRescueConfig, _candidate_local_score
from benchmarks.reference_v1.model_adapters import RtmlibPoseAdapter, YoloPoseAdapter
from reference_v1.pipeline import POSE_MODEL_PATH
from reference_v1.human_ball import JOINTS
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import full_pool

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = EXAM / "PREDICTIONS"
ANCHOR_DIR = EXAM / "V4_INTERACTION_ANCHOR"
V1 = ANCHOR_DIR / "INTERACTION_ANCHORS_V1.json"
V2 = ANCHOR_DIR / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def wrists(pose: dict | None) -> list[tuple[str, tuple[float, float]]]:
    if not pose:
        return []
    confidence = pose["confidence"]
    points = pose["keypoints"]
    return [
        (side, (float(points[index][0]), float(points[index][1])))
        for side, index in (("left", 9), ("right", 10))
        if float(confidence[index]) >= 0.25
    ]


def event_pose_relations(benchmark: Path, start: int, end: int, person=None, pose_model=None) -> dict[str, list[dict]]:
    """Build a prediction-independent two-side pose context around one event."""
    person = person or YoloPoseAdapter(POSE_MODEL_PATH, tracker="largest")
    pose_model = pose_model or RtmlibPoseAdapter("rtmpose")
    output = {"left": [], "right": []}
    for frame in range(start, end + 1):
        image = cv2.imread(str(benchmark / "frames" / f"frame_{frame:06d}.jpg"))
        if image is None:
            continue
        person_pose, _ = person.infer(image)
        refined, _ = pose_model.infer(image, None if person_pose is None else person_pose["bbox"])
        if not refined:
            continue
        for side, joints in JOINTS.items():
            confidence = refined["confidence"]
            pose_confidence = min(float(confidence[index]) for index in joints.values())
            if pose_confidence < 0.25:
                continue
            relation = {
                "frame": frame,
                "pose_confidence": pose_confidence,
                # The frozen A2 decoder reconstructs pose confidence as
                # evidence_reliability / ball_confidence.  This research-only
                # pose context has no ball observation, so 1.0 is a carrier
                # denominator, not claimed detector evidence.
                "ball_confidence": 1.0,
                "ball_confidence_carrier_only": True,
                "evidence_reliability": pose_confidence,
                "provenance": ["event_local_rtmpose", "pose_only_context_no_ball_observation"],
            }
            for name, index in joints.items():
                relation[name] = [float(refined["keypoints"][index][0]), float(refined["keypoints"][index][1])]
            output[side].append(relation)
    return output


def dual_wrist_interaction_anchor(benchmark: Path, x1: dict, event: int,
                                  person=None, pose_model=None):
    """Find a direct pre-event anchor without depending on X2's chosen pose peak."""
    person = person or YoloPoseAdapter(POSE_MODEL_PATH, tracker="largest")
    pose_model = pose_model or RtmlibPoseAdapter("rtmpose")
    pools = full_pool(x1)
    fps = float(load(benchmark / "canonical_manifest.json")["fps"])
    config = PreReleaseRescueConfig()
    all_pose_rows = []
    for start_offset, end_offset, search_name in (
        (0.7, 0.4, "PRIMARY_EARLY_HAND_CONTROL"),
        (0.45, 0.05, "LATE_POSE_VISIBILITY_FALLBACK"),
    ):
        start, end = event - round(start_offset * fps), event - round(end_offset * fps)
        states: list[tuple[float, list, list[str]]] = []
        completed = []
        pose_rows = []
        for frame in range(max(min(pools), start), min(max(pools), end) + 1):
            image = cv2.imread(str(benchmark / "frames" / f"frame_{frame:06d}.jpg"))
            person_pose, _ = person.infer(image)
            refined, _ = pose_model.infer(image, None if person_pose is None else person_pose["bbox"])
            wrist_options = wrists(refined)
            pose_rows.append({"frame": frame, "wrists": [{"side": side, "xy": list(xy)} for side, xy in wrist_options]})
            candidates = []
            for candidate in pools.get(frame, []):
                distances = [
                    (math.hypot(candidate.center_x - xy[0], candidate.center_y - xy[1]) /
                     max(candidate.short_side or 1.0, 1.0), side)
                    for side, xy in wrist_options
                ]
                if distances and min(distances)[0] <= config.alternative_near_distance_diameters:
                    candidates.append((candidate, min(distances)))
            next_states = []
            for candidate, (hand_distance, side) in candidates:
                hand = math.exp(-hand_distance / config.hand_distance_scale_diameters)
                evidence, multi = _candidate_local_score(candidate, config)
                for parent in states or [None]:
                    continuity = 0.5
                    if parent:
                        previous = parent[1][-1]
                        scale = max((previous.short_side + candidate.short_side) / 2.0, 1.0)
                        continuity = math.exp(-math.hypot(candidate.center_x - previous.center_x,
                                                         candidate.center_y - previous.center_y) / scale / 5.0)
                    score = (parent[0] if parent else 0.0) + 0.55 * hand + 0.25 * evidence + 0.10 * multi + 0.10 * continuity
                    next_states.append((score, [*(parent[1] if parent else []), candidate],
                                        [*(parent[2] if parent else []), side]))
            if not next_states:
                completed.extend(states)
                states = []
            else:
                next_states.sort(key=lambda item: (len(item[1]), item[0]), reverse=True)
                states = next_states[:config.beam_width]
        completed.extend(states)
        all_pose_rows.extend(pose_rows)
        eligible = [state for state in completed if len(state[1]) >= config.alternative_min_consecutive_frames]
        if eligible:
            best = max(eligible, key=lambda state: (state[1][-1].frame_index, len(state[1]), state[0] / len(state[1])))
            candidate, side = best[1][-1], best[2][-1]
            return (candidate.frame_index, candidate, event, fps), {
                "reason": "consecutive_direct_hand_ball_path_dual_wrist_rtmpose",
                "event_frame": event,
                "search_window": search_name,
                "anchor_wrist_side": side,
                "path_length": len(best[1]),
                "path": [{"frame": item.frame_index, "candidate_id": item.observation_id,
                          "xy": [round(item.center_x, 3), round(item.center_y, 3)], "wrist_side": item_side}
                         for item, item_side in zip(best[1], best[2])],
                "dual_wrist_pose": pose_rows,
            }
    return None, {"reason": "no_three_frame_direct_hand_ball_path_dual_wrist_rtmpose",
                  "event_frame": event, "dual_wrist_pose": all_pose_rows}


def main() -> None:
    payload = load(V1)
    missing = [row for row in payload["cases"] if row["anchor"] is None]
    if not missing:
        V2.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    person = YoloPoseAdapter(POSE_MODEL_PATH, tracker="largest")
    pose_model = RtmlibPoseAdapter("rtmpose")
    config = PreReleaseRescueConfig()
    for row in missing:
        case = int(row["case"])
        base = PRED / f"CASE_{case:02d}" / "A2_BASELINE"
        x1 = load(base / "FIRST_PASS_X1.json")
        pools = full_pool(x1)
        event = int(row["evidence"]["event_frame"])
        start, end = event - round(0.7 * 30.0), event - round(0.4 * 30.0)
        frames = EXAM / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        states: list[tuple[float, list, list[str]]] = []
        completed = []
        pose_rows = []
        for frame in range(start, end + 1):
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            person_pose, _ = person.infer(image)
            refined, _ = pose_model.infer(image, None if person_pose is None else person_pose["bbox"])
            wrist_options = wrists(refined)
            pose_rows.append({"frame": frame, "wrists": [{"side": side, "xy": list(xy)} for side, xy in wrist_options]})
            candidates = []
            for candidate in pools.get(frame, []):
                distances = [
                    (math.hypot(candidate.center_x - xy[0], candidate.center_y - xy[1]) / max(candidate.short_side or 1.0, 1.0), side)
                    for side, xy in wrist_options
                ]
                if distances and min(distances)[0] <= config.alternative_near_distance_diameters:
                    candidates.append((candidate, min(distances)))
            next_states = []
            for candidate, (hand_distance, side) in candidates:
                hand = math.exp(-hand_distance / config.hand_distance_scale_diameters)
                evidence, multi = _candidate_local_score(candidate, config)
                for parent in states or [None]:
                    if parent:
                        previous = parent[1][-1]
                        scale = max((previous.short_side + candidate.short_side) / 2.0, 1.0)
                        continuity = math.exp(-math.hypot(candidate.center_x - previous.center_x, candidate.center_y - previous.center_y) / scale / 5.0)
                    else:
                        continuity = 0.5
                    score = (parent[0] if parent else 0.0) + 0.55 * hand + 0.25 * evidence + 0.10 * multi + 0.10 * continuity
                    next_states.append((score, [*(parent[1] if parent else []), candidate], [*(parent[2] if parent else []), side]))
            if not next_states:
                completed.extend(states)
                states = []
            else:
                next_states.sort(key=lambda item: (len(item[1]), item[0]), reverse=True)
                states = next_states[:config.beam_width]
        completed.extend(states)
        eligible = [state for state in completed if len(state[1]) >= config.alternative_min_consecutive_frames]
        if not eligible:
            row["evidence"] = {**row["evidence"], "dual_wrist_recovery": "no_three_frame_path", "dual_wrist_pose": pose_rows}
            print(f"CASE {case:02d}: still no anchor", flush=True)
            continue
        best = max(eligible, key=lambda state: (state[1][-1].frame_index, len(state[1]), state[0] / len(state[1])))
        candidate, side = best[1][-1], best[2][-1]
        row["anchor"] = {
            "frame": candidate.frame_index,
            "candidate_id": candidate.observation_id,
            "xy": [round(candidate.center_x, 3), round(candidate.center_y, 3)],
            "pose_frame": row["evidence"].get("pose_frame"),
            "fps": 30.0,
        }
        row["evidence"] = {
            **row["evidence"],
            "reason": "consecutive_direct_hand_ball_path_dual_wrist_rtmpose",
            "dual_wrist_recovery": "recovered",
            "anchor_wrist_side": side,
            "path_length": len(best[1]),
            "path": [
                {"frame": item.frame_index, "candidate_id": item.observation_id,
                 "xy": [round(item.center_x, 3), round(item.center_y, 3)], "wrist_side": item_side}
                for item, item_side in zip(best[1], best[2])
            ],
            "dual_wrist_pose": pose_rows,
        }
        print(f"CASE {case:02d}: recovered f{candidate.frame_index} {candidate.observation_id} side={side}", flush=True)
    payload["schema_version"] = "P_EYE_V4_INTERACTION_ANCHORS_V2_DUAL_WRIST"
    payload["ground_truth_read"] = False
    V2.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
