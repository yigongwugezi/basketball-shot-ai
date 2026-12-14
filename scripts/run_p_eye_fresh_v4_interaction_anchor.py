#!/usr/bin/env python3
"""Find a current-shot anchor from a consecutive pre-release hand-ball path.

This is deliberately tracker-free.  Every path item must be an existing
detector candidate close to the shooting wrist.  Other basketball detections
remain in the pool but cannot win merely by being static and persistent.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    _candidate_local_score,
    build_candidates,
    wrist_track_from_x2,
)
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = EXAM / "PREDICTIONS"
OUT = EXAM / "V4_INTERACTION_ANCHOR"


@dataclass
class PathState:
    score: float
    candidates: list


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def distance_diameters(candidate, point) -> float:
    return math.hypot(candidate.center_x - point[0], candidate.center_y - point[1]) / max(candidate.short_side or 1.0, 1.0)


def interaction_anchor(x1: dict, x2: dict, event_frame: int):
    config = PreReleaseRescueConfig()
    pools = build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))
    _, wrists = wrist_track_from_x2(x2)
    release = x2.get("human_ball_release") or {}
    pose = int((release.get("release_pose") or {}).get("pose_only_frame") or (x2.get("summary") or {}).get("pose_only_release_frame"))
    fps = float(release.get("fps") or 30.0)
    # The shot miner supplied this event time before P-EYE inference.  Use it
    # to associate identity with this shot instead of a later shot in the same
    # 3.7-second clip.  The window is time-relative, never a case/frame rule.
    # Anchor while the ball is still hand-controlled.  The miner peak is a
    # pose/motion event, so querying at the peak can already be post-release
    # and lets false detections near the empty hand win.  A short interval
    # 0.7--0.4 s before the event is the direct-evidence initialization zone.
    def search(start_offset: float, end_offset: float):
        start = max(min(pools), event_frame - round(start_offset * fps))
        end = min(max(pools), event_frame - round(end_offset * fps))
        beam: list[PathState] = []
        completed: list[PathState] = []
        detail = []
        for frame in range(start, end + 1):
            wrist = wrists.get(frame)
            if wrist is None:
                if beam:
                    completed.extend(beam)
                    beam = []
                continue
            candidates = [
                candidate for candidate in pools.get(frame, [])
                if distance_diameters(candidate, wrist) <= config.alternative_near_distance_diameters
            ]
            next_beam = []
            for candidate in candidates:
                hand = math.exp(-distance_diameters(candidate, wrist) / config.hand_distance_scale_diameters)
                evidence, multi_eye = _candidate_local_score(candidate, config)
                parents = beam or [None]
                for parent in parents:
                    if parent is not None:
                        previous = parent.candidates[-1]
                        scale = max((previous.short_side + candidate.short_side) / 2.0, 1.0)
                        jump = math.hypot(candidate.center_x - previous.center_x, candidate.center_y - previous.center_y) / scale
                        continuity = math.exp(-jump / 5.0)
                    else:
                        continuity = 0.5
                    increment = 0.55 * hand + 0.25 * evidence + 0.10 * multi_eye + 0.10 * continuity
                    next_beam.append(PathState((parent.score if parent else 0.0) + increment, [*(parent.candidates if parent else []), candidate]))
            if not next_beam:
                if beam:
                    completed.extend(beam)
                beam = []
                continue
            next_beam.sort(key=lambda state: (len(state.candidates), state.score), reverse=True)
            beam = next_beam[:config.beam_width]
            detail.append({"frame": frame, "near_hand_candidate_count": len(candidates)})
        completed.extend(beam)
        return [state for state in completed if len(state.candidates) >= config.alternative_min_consecutive_frames], detail

    eligible, detail = search(0.7, 0.4)
    search_window = "PRIMARY_EARLY_HAND_CONTROL"
    if not eligible:
        # Some camera/pose regimes expose the wrist only late. Preserve the
        # same direct-evidence and three-consecutive-frame requirements, but
        # allow a second search that still ends before the pose event.
        eligible, detail = search(0.45, 0.05)
        search_window = "LATE_POSE_VISIBILITY_FALLBACK"
    if not eligible:
        return None, {"reason": "no_three_frame_direct_hand_ball_path", "pose_frame": pose, "event_frame": event_frame, "search_window": search_window, "detail": detail}
    # Prefer the path that survives latest toward pose, then its mean evidence.
    best = max(eligible, key=lambda state: (state.candidates[-1].frame_index, len(state.candidates), state.score / len(state.candidates)))
    anchor = best.candidates[-1]
    return (anchor.frame_index, anchor, pose, fps), {
        "reason": "consecutive_direct_hand_ball_path",
        "pose_frame": pose,
        "event_frame": event_frame,
        "search_window": search_window,
        "path_length": len(best.candidates),
        "mean_score": round(best.score / len(best.candidates), 6),
        "path": [
            {
                "frame": candidate.frame_index,
                "candidate_id": candidate.observation_id,
                "xy": [round(candidate.center_x, 3), round(candidate.center_y, 3)],
                "sources": list(candidate.sources),
                "raw_confidence": round(candidate.raw_confidence, 6),
                "hand_distance_diameters": round(distance_diameters(candidate, wrists[candidate.frame_index]), 6),
            }
            for candidate in best.candidates
        ],
    }


def render(case: int, x1: dict, x2: dict, anchor, evidence: dict) -> None:
    pools = build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))
    _, wrists = wrist_track_from_x2(x2)
    selected = {row["frame"]: row["candidate_id"] for row in evidence.get("path", [])}
    pose = evidence["pose_frame"]
    event = evidence["event_frame"]
    frames = EXAM / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
    center = anchor[0] if anchor else event
    chosen = list(range(max(0, center - 5), center + 6, 2))
    tiles = []
    for frame in chosen:
        image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
        if image is None:
            continue
        for candidate in pools.get(frame, []):
            center = round(candidate.center_x), round(candidate.center_y)
            cv2.circle(image, center, 7, (0, 165, 255), 1, cv2.LINE_AA)
            if candidate.observation_id == selected.get(frame):
                cv2.circle(image, center, 14, (0, 255, 0), 3, cv2.LINE_AA)
        wrist = wrists.get(frame)
        if wrist:
            cv2.drawMarker(image, (round(wrist[0]), round(wrist[1])), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if anchor and frame == anchor[0]:
            cv2.putText(image, "ANCHOR", (round(anchor[1].center_x) + 12, round(anchor[1].center_y)), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (280, 25), (0, 0, 0), -1)
        cv2.putText(image, f"CASE {case:02d} f{frame} event={event} pose={pose}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(image, (426, 240)))
    while len(tiles) < 6:
        tiles.append(tiles[-1] * 0)
    cv2.imwrite(str(OUT / f"CASE_{case:02d}_interaction_anchor.jpg"), cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:6])]), [cv2.IMWRITE_JPEG_QUALITY, 97])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = load(EXAM / "FROZEN_FRESH25.json")
    event_frames = {
        int(row["case"]): round((float(row["proposal_peak_time"]) - float(row["parent_clip_start_time"])) * 30.0)
        for row in frozen["cases"]
    }
    rows = []
    for case in range(1, 26):
        base = PRED / f"CASE_{case:02d}" / "A2_BASELINE"
        x1 = load(base / "FIRST_PASS_X1.json")
        x2 = load(base / "FIRST_PASS_X2_X2_2.json")
        try:
            anchor, evidence = interaction_anchor(x1, x2, event_frames[case])
        except (TypeError, ValueError):
            anchor, evidence = None, {"reason": "pose_or_wrist_unavailable", "pose_frame": None}
        row = {
            "case": case,
            "anchor": None if anchor is None else {
                "frame": anchor[0], "candidate_id": anchor[1].observation_id,
                "xy": [round(anchor[1].center_x, 3), round(anchor[1].center_y, 3)],
                "pose_frame": anchor[2], "fps": anchor[3],
            },
            "evidence": evidence,
        }
        rows.append(row)
        if evidence.get("pose_frame") is not None:
            render(case, x1, x2, anchor, evidence)
        print(f"CASE {case:02d}: {row['anchor']}; {evidence['reason']}", flush=True)
    (OUT / "INTERACTION_ANCHORS_V1.json").write_text(json.dumps({
        "schema_version": "P_EYE_V4_INTERACTION_ANCHORS_V1",
        "ground_truth_read": False,
        "cases": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
