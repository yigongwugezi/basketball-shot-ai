#!/usr/bin/env python3
"""Render V5 post-loss lifecycle diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = ROOT / "V5_FLIGHT_LIFECYCLE_REVIEW"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def track(path: Path):
    return {int(row["frame_index"]): row for row in load(path).get("track") or []}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=int, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        pred = ROOT / "PREDICTIONS" / f"CASE_{case:02d}"
        v4_root = pred / "V4_EVENT_HAND_BALL_TAPNEXT"
        v5_root = pred / "V5_VISIBILITY_AWARE_FLIGHT_LIFECYCLE"
        result = load(v5_root / "RESULT.json")
        v4 = track(v4_root / "IDENTITY.json")
        v5 = track(v5_root / "IDENTITY.json")
        trace = {int(frame): row for frame, row in load(v4_root / "TAPNEXT_TRACE_FULL.json").items()}
        lost = int(result.get("tracker_drift_veto_frame") or result["first_tracker_not_visible"])
        selected = list(range(max(0, lost - 8), min(112, lost + 49), 4))[:15]
        tiles = []
        frames = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        for frame in selected:
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            for row, color, label in ((v4.get(frame), (0, 255, 0), "V4"), (v5.get(frame), (0, 165, 255), "V5 direct")):
                if row and row.get("center_x_px") is not None:
                    point = round(row["center_x_px"]), round(row["center_y_px"])
                    cv2.circle(image, point, 12, color, 2, cv2.LINE_AA)
                    cv2.putText(image, label, (point[0] + 8, point[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
            tap = trace.get(frame)
            if tap:
                point = round(tap["xy"][0]), round(tap["xy"][1])
                color = (255, 0, 0) if tap["visible"] else (90, 90, 90)
                cv2.drawMarker(image, point, color, cv2.MARKER_CROSS, 15, 2)
            cv2.rectangle(image, (0, 0), (390, 24), (0, 0, 0), -1)
            cv2.putText(image, f"CASE{case:02d} f{frame} lost={lost}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(cv2.resize(image, (426, 240)))
        while len(tiles) < 15:
            tiles.append(tiles[-1] * 0)
        sheet = cv2.vconcat([cv2.hconcat(tiles[index:index + 5]) for index in range(0, 15, 5)])
        target = OUT / f"CASE_{case:02d}_post_loss.jpg"
        cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(target)


if __name__ == "__main__":
    main()
