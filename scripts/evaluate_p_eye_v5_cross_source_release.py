#!/usr/bin/env python3
"""Run the frozen event-local release decoder on three burned source shifts."""
from __future__ import annotations

import json
import math
import sys
import argparse
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.reference_v1.model_adapters import RtmlibPoseAdapter, YoloPoseAdapter
from reference_v1.pipeline import POSE_MODEL_PATH
from scripts.evaluate_p_eye_v5_event_local_release import decode

DEFAULT_BENCHMARK = Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def wrists(pose: dict | None, ball_xy: tuple[float, float], diameter: float) -> list[dict]:
    if not pose:
        return []
    rows = []
    for side, index in (("left", 9), ("right", 10)):
        confidence = float(pose["confidence"][index])
        if confidence < 0.25:
            continue
        x, y = map(float, pose["keypoints"][index][:2])
        rows.append({
            "side": side,
            "xy": [x, y],
            "confidence": confidence,
            "distance_diameters": math.hypot(ball_xy[0] - x, ball_xy[1] - y) / diameter,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--intervals", nargs="+", type=int, default=[2])
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    gt_path = args.gt.resolve() if args.gt else benchmark / "CROSS_SOURCE_RELEASE_GT_V1.json"
    summary = {row["benchmark"]: row for row in load(benchmark / "V5_CROSS_SOURCE_SUMMARY.json")["cases"]}
    person_model = YoloPoseAdapter(POSE_MODEL_PATH, tracker="largest")
    pose_model = RtmlibPoseAdapter("rtmpose")
    predictions = []
    signal_cases = []
    for name, meta in sorted(summary.items()):
        if meta["status"] != "V5_APPLIED":
            continue
        root = benchmark / name
        identity = load(root / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json")
        track = {int(row["frame_index"]): row for row in identity.get("track") or []}
        event, anchor = int(meta["event_frame"]), int(meta["anchor_frame"])
        diameters = [float(row["apparent_short_side_px"]) for row in track.values() if row.get("apparent_short_side_px")]
        fallback_diameter = sorted(diameters)[len(diameters) // 2]
        signals = []
        for frame in range(max(min(track), event - 18), min(max(track), event + 8) + 1):
            ball = track.get(frame)
            if ball is None:
                continue
            image = cv2.imread(str(root / "frames" / f"frame_{frame:06d}.jpg"))
            person, _ = person_model.infer(image)
            pose, _ = pose_model.infer(image, None if person is None else person["bbox"])
            xy = float(ball["center_x_px"]), float(ball["center_y_px"])
            diameter = max(float(ball.get("apparent_short_side_px") or fallback_diameter), 1.0)
            wrist_rows = wrists(pose, xy, diameter)
            signals.append({
                "frame": frame,
                "ball_xy": list(xy),
                "ball_diameter_px": diameter,
                "wrists": wrist_rows,
                "direct_ball_observation": bool((ball.get("x2_3_provenance") or {}).get("direct", True)),
            })
        anchor_signal = min(signals, key=lambda row: abs(row["frame"] - anchor))
        shooting_wrist = min(anchor_signal["wrists"], key=lambda row: row["distance_diameters"], default=None)
        if shooting_wrist is None:
            result = {"status": "WITHHELD_NO_SHOOTING_WRIST", "release_frame": None}
            side = None
        else:
            side = shooting_wrist["side"]
            result = decode({"event_frame": event, "signals": signals}, side, tuple(sorted(set(args.intervals))))
        result.update({"benchmark": name, "event_frame": event, "anchor_frame": anchor, "shooting_wrist_side": side})
        predictions.append(result)
        signal_cases.append({"benchmark": name, "event_frame": event, "anchor_frame": anchor,
                             "shooting_wrist_side": side, "signals": signals})
        print(name, result, flush=True)

    (benchmark / "RELEASE_SIGNALS_V1.json").write_text(json.dumps({
        "ground_truth_read": False, "cases": signal_cases,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Frozen GT is opened only after predictions are complete.
    gt = {(row.get("benchmark") or row.get("bv")): row for row in load(gt_path)["cases"]}
    for row in predictions:
        row["release_gt"] = gt[row["benchmark"]]["release_frame"]
        row["error_frames"] = None if row["release_frame"] is None else row["release_frame"] - row["release_gt"]
        row["release_within_2"] = row["error_frames"] is not None and abs(row["error_frames"]) <= 2
    payload = {
        "schema_version": "P_EYE_V5_CROSS_SOURCE_RELEASE_ABLATION_V1",
        "scope": "Three-source burned regression with release GT frozen before decoder execution.",
        "decoder": "unchanged P_EYE_V5_EVENT_LOCAL_RELEASE_ABLATION_V1",
        "release_within_2": sum(row["release_within_2"] for row in predictions),
        "case_count": len(predictions),
        "cases": predictions,
    }
    stem = "P_EYE_V5_CROSS_SOURCE_RELEASE_ABLATION_V1" if args.intervals == [2] else "P_EYE_V5_CROSS_SOURCE_RELEASE_MULTISCALE_ABLATION_V1"
    path = benchmark / f"{stem}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P-EYE V5 Cross-source Release Ablation V1", "",
        "Three-source burned regression. Release labels were frozen before this decoder run.", "",
        f"Release +/-2: **{payload['release_within_2']}/{payload['case_count']}**", "",
        "| Source | GT | Prediction | Error | Result |", "|---|---:|---:|---:|---|",
    ]
    for row in predictions:
        lines.append(f"| {row['benchmark']} | {row['release_gt']} | {row['release_frame'] if row['release_frame'] is not None else '-'} | {row['error_frames'] if row['error_frames'] is not None else '-'} | {'PASS' if row['release_within_2'] else 'FAIL'} |")
    (benchmark / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
