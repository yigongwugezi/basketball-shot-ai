#!/usr/bin/env python3
"""Render clean current-shot-only V5 videos for visual review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = ROOT / "V5_CLEAN_DEMOS"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=int, required=True)
    args = parser.parse_args()
    hoops = {int(row["case"]): row for row in load(ROOT / "V5_HOOP_EVIDENCE.json")["cases"]}
    OUT.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        method = ROOT / "PREDICTIONS" / f"CASE_{case:02d}" / "V5_VISIBILITY_AWARE_FLIGHT_LIFECYCLE"
        identity = {int(row["frame_index"]): row for row in load(method / "IDENTITY.json").get("track") or []}
        result = load(method / "RESULT.json")
        frame_dir = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        first = cv2.imread(str(frame_dir / "frame_000000.jpg"))
        height, width = first.shape[:2]
        target = OUT / f"CASE_{case:02d}_CURRENT_SHOT_V5.mp4"
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
        terminal = result.get("terminal_frame")
        drift = result.get("tracker_drift_veto_frame")
        hoop = hoops[case].get("hoop_xyxy")
        for frame in range(112):
            image = cv2.imread(str(frame_dir / f"frame_{frame:06d}.jpg"))
            if hoop:
                x1, y1, x2, y2 = map(round, hoop)
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 190, 0), 2, cv2.LINE_AA)
                cv2.putText(image, "HOOP", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 190, 0), 1, cv2.LINE_AA)
            item = identity.get(frame)
            status = "SEARCHING CURRENT SHOT"
            if item and item.get("center_x_px") is not None:
                direct = item.get("observation_type") != "AMBIGUOUS"
                if direct:
                    x, y = round(item["center_x_px"]), round(item["center_y_px"])
                    radius = max(7, round(float(item.get("apparent_short_side_px") or 10.0) / 2.0))
                    cv2.circle(image, (x, y), radius + 5, (0, 165, 255), 3, cv2.LINE_AA)
                    cv2.putText(image, "CURRENT SHOT BALL", (x + 10, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 165, 255), 2, cv2.LINE_AA)
                    status = "DIRECT BALL IDENTITY"
                else:
                    status = "AMBIGUOUS - TRUST WITHHELD"
            if drift is not None and frame == int(drift):
                status = "TRACKER DRIFT VETO / DIRECT REACQUISITION"
            if terminal is not None and frame >= int(terminal):
                status = "RIM INTERACTION - TRACK COMPLETE"
            cv2.rectangle(image, (0, 0), (width, 34), (15, 15, 15), -1)
            cv2.putText(image, f"P-EYE V5  |  CASE {case:02d}  |  {status}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .58, (245, 245, 245), 2, cv2.LINE_AA)
            writer.write(image)
        writer.release()
        print(target)


if __name__ == "__main__":
    main()
