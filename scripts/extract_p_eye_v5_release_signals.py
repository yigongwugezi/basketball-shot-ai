#!/usr/bin/env python3
"""Extract event-local hand/ball separation signals without reading release GT."""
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

from benchmarks.reference_v1.model_adapters import RtmlibPoseAdapter, YoloPoseAdapter
from reference_v1.pipeline import POSE_MODEL_PATH

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = EXAM / "V5_EVENT_LOCAL_RELEASE"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    anchors = {int(row["case"]): row for row in load(
        EXAM / "V4_INTERACTION_ANCHOR" / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"
    )["cases"]}
    person_model = YoloPoseAdapter(POSE_MODEL_PATH, tracker="largest")
    pose_model = RtmlibPoseAdapter("rtmpose")
    rows = []
    for case, anchor_record in sorted(anchors.items()):
        if anchor_record.get("anchor") is None:
            rows.append({"case": case, "status": "WITHHELD_NO_CURRENT_SHOT_ANCHOR", "signals": []})
            continue
        event = int(anchor_record["evidence"]["event_frame"])
        identity_path = EXAM / "PREDICTIONS" / f"CASE_{case:02d}" / "V5_VISIBILITY_AWARE_FLIGHT_LIFECYCLE" / "IDENTITY.json"
        if not identity_path.is_file():
            rows.append({"case": case, "status": "WITHHELD_NO_V5_IDENTITY", "signals": []})
            continue
        identity = load(identity_path)
        ball = {int(item["frame_index"]): item for item in identity.get("track") or []}
        for item in anchor_record["evidence"].get("path") or []:
            ball.setdefault(int(item["frame"]), {
                "center_x_px": float(item["xy"][0]),
                "center_y_px": float(item["xy"][1]),
                "apparent_short_side_px": None,
                "observation_id": item["candidate_id"],
            })
        diameters = [float(item["apparent_short_side_px"]) for item in ball.values() if item.get("apparent_short_side_px")]
        fallback_diameter = sorted(diameters)[len(diameters) // 2]
        frames = EXAM / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        signals = []
        previous_ball = None
        for frame in range(max(min(ball), event - 18), min(max(ball), event + 8) + 1):
            item = ball.get(frame)
            if item is None:
                previous_ball = None
                continue
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            person, _ = person_model.infer(image)
            pose, _ = pose_model.infer(image, None if person is None else person["bbox"])
            x, y = float(item["center_x_px"]), float(item["center_y_px"])
            diameter = max(float(item.get("apparent_short_side_px") or fallback_diameter), 1.0)
            wrists = []
            if pose:
                for side, index in (("left", 9), ("right", 10)):
                    confidence = float(pose["confidence"][index])
                    if confidence >= 0.25:
                        wx, wy = map(float, pose["keypoints"][index][:2])
                        wrists.append({
                            "side": side, "xy": [wx, wy], "confidence": confidence,
                            "distance_diameters": math.hypot(x - wx, y - wy) / diameter,
                        })
            nearest = min(wrists, key=lambda row: row["distance_diameters"], default=None)
            speed = None if previous_ball is None else math.hypot(x - previous_ball[0], y - previous_ball[1])
            signals.append({
                "frame": frame,
                "ball_xy": [x, y],
                "ball_diameter_px": diameter,
                "ball_speed_px_per_frame": speed,
                "nearest_wrist_side": None if nearest is None else nearest["side"],
                "nearest_wrist_distance_diameters": None if nearest is None else nearest["distance_diameters"],
                "wrists": wrists,
                "direct_ball_observation": not str(item.get("observation_id", "")).endswith("tapnext_ambiguous"),
            })
            previous_ball = (x, y)
        rows.append({"case": case, "status": "AVAILABLE", "event_frame": event, "signals": signals})
        print(f"CASE {case:02d}: {len(signals)} frames", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "RELEASE_SIGNALS_V1.json").write_text(json.dumps({
        "schema_version": "P_EYE_V5_EVENT_LOCAL_RELEASE_SIGNALS_V1",
        "ground_truth_read": False,
        "identity_source": "V5 current-shot direct detector path; tracker-only points cannot establish release",
        "pose_source": "RTMPose body7 via existing local ONNX runtime",
        "window": "event-18 through event+8, clipped to available current-shot identity",
        "cases": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
