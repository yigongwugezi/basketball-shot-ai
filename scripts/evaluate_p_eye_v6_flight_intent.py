#!/usr/bin/env python3
"""Measure post-release outcome evidence without changing P-EYE decisions."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def direct(row: dict) -> bool:
    return row.get("observation_type") not in {"AMBIGUOUS", "INTERPOLATED"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()
    labels = {row["candidate_id"]: row["label"] for row in load(args.labels)["cases"]}
    output = []
    for case in sorted(path for path in args.benchmark.iterdir() if path.name in labels):
        method = case / "eval" / "V5_CROSS_SOURCE"
        result = load(method / "RESULT.json")
        release = result.get("final_strict_release_frame")
        identity = load(method / "IDENTITY.json")
        track = {int(row["frame_index"]): row for row in identity.get("track") or [] if direct(row)}
        hoop_path = case / "eval" / "V5_OWLV2_HOOP_ABLATION" / "HOOP.json"
        hoop = load(hoop_path).get("hoop_xyxy") if hoop_path.is_file() else None
        x2 = load(case / "eval" / "A2_BASELINE" / "FIRST_PASS_X2_X2_2.json")
        pose = {int(row["frame"]): row for row in (x2.get("human_ball_release") or {}).get("contact_state_sequence") or []}
        row = {"candidate_id": case.name, "label": labels[case.name], "status": result["status"],
               "release_frame": release, "hoop_available": hoop is not None}
        if release is None or release not in track:
            row["measurement_status"] = "WITHHELD_NO_RELEASE_TRACK_INTERSECTION"
            output.append(row)
            continue
        points = [(frame, track[frame]) for frame in sorted(track) if release <= frame <= release + 30]

        start = points[0][1]
        sx, sy = float(start["center_x_px"]), float(start["center_y_px"])
        diameter = max(float(start.get("apparent_short_side_px") or 1.0), 1.0)
        distances = []
        if hoop:
            hx, hy = (hoop[0] + hoop[2]) / 2.0, (hoop[1] + hoop[3]) / 2.0
            distances = [math.hypot(float(item["center_x_px"]) - hx, float(item["center_y_px"]) - hy)
                         for _, item in points]
            goal = (hx - sx, hy - sy)
            net = (float(points[-1][1]["center_x_px"]) - sx, float(points[-1][1]["center_y_px"]) - sy)
            goal_cosine = ((goal[0] * net[0] + goal[1] * net[1]) / max(math.hypot(*goal) * math.hypot(*net), 1e-6))
        else:
            goal_cosine = None
        wrist_distances = []
        for frame, item in points:
            wrist = pose.get(frame, {}).get("wrist")
            if wrist:
                wrist_distances.append(math.hypot(float(item["center_x_px"]) - wrist[0],
                                                  float(item["center_y_px"]) - wrist[1]) /
                                       max(float(item.get("apparent_short_side_px") or diameter), 1.0))
        row.update({
            "measurement_status": "AVAILABLE",
            "direct_frames_30": len(points),
            "net_displacement_diameters": round(math.hypot(float(points[-1][1]["center_x_px"]) - sx,
                                                              float(points[-1][1]["center_y_px"]) - sy) / diameter, 4),
            "maximum_rise_diameters": round(max((sy - float(item["center_y_px"])) / diameter for _, item in points), 4),
            "goal_alignment_cosine": None if goal_cosine is None else round(goal_cosine, 4),
            "maximum_goal_progress_diameters": None if not distances else round((distances[0] - min(distances)) / diameter, 4),
            "goal_progress_at_last_diameters": None if not distances else round((distances[0] - distances[-1]) / diameter, 4),
            "goal_progress_step_fraction": None if len(distances) < 2 else round(sum(b < a for a, b in zip(distances, distances[1:])) / (len(distances) - 1), 4),
            "wrist_distance_samples": len(wrist_distances),
            "separated_wrist_frames": sum(value >= 2.5 for value in wrist_distances),
            "recontact_after_separation": any(value <= 1.25 for value in wrist_distances[3:]),
            "owlv2_rim_arrival_frame": (load(case / "eval" / "V5_OWLV2_HOOP_ABLATION" / "IDENTITY.json").get("recovery_v5_flight_lifecycle") or {}).get("rim_arrival_frame")
            if (case / "eval" / "V5_OWLV2_HOOP_ABLATION" / "IDENTITY.json").is_file() else None,
        })
        output.append(row)
    payload = {"schema_version": "P_EYE_V6_FLIGHT_INTENT_DIAGNOSTIC_V1", "ground_truth_used_for_scoring_only": True,
               "decision_changed": False, "cases": output}
    destination = args.benchmark.parent / "FLIGHT_INTENT_DIAGNOSTIC_V1.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
