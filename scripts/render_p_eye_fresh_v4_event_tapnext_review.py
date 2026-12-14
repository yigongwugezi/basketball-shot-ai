#!/usr/bin/env python3
"""Render event-conditioned TAPNext diagnostics for completed V4 cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
METHOD = "V4_EVENT_HAND_BALL_TAPNEXT"
OUT = ROOT / "V4_EVENT_TAPNEXT_REVIEW"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def track(path: Path):
    return {int(row["frame_index"]): row for row in load(path).get("track") or []}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=int, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {int(row["case"]): row for row in load(ROOT / "FRESH_V3_RELEASE_GT_V1.json")["cases"]}
    for case in args.cases:
        pred = ROOT / "PREDICTIONS" / f"CASE_{case:02d}"
        method = pred / METHOD
        result = load(method / "RESULT.json")
        trace = {int(frame): row for frame, row in load(method / "TAPNEXT_TRACE_FULL.json").items()}
        identity = track(method / "IDENTITY.json")
        a2 = track(pred / "A2_BASELINE" / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        frames = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        anchor = int(result["anchor"]["frame"])
        selected_frames = list(range(anchor, min(112, anchor + 57), 4))[:15]
        tiles = []
        for frame in selected_frames:
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            for row, color, label in (
                (a2.get(frame), (255, 255, 0), "A2"),
                (identity.get(frame), (0, 255, 0), "V4 direct"),
            ):
                if row and row.get("center_x_px") is not None:
                    point = round(row["center_x_px"]), round(row["center_y_px"])
                    cv2.circle(image, point, 12, color, 2, cv2.LINE_AA)
                    cv2.putText(image, label, (point[0] + 9, point[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
            tap = trace.get(frame)
            if tap:
                point = round(tap["xy"][0]), round(tap["xy"][1])
                color = (255, 0, 0) if tap["visible"] else (90, 90, 90)
                cv2.drawMarker(image, point, color, cv2.MARKER_CROSS, 16, 2)
            cv2.rectangle(image, (0, 0), (350, 24), (0, 0, 0), -1)
            visible = None if tap is None else tap["visible"]
            cv2.putText(image, f"CASE{case:02d} f{frame} GTrel={gt[case]['release_frame']} TAPvis={visible}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(cv2.resize(image, (426, 240)))
        while len(tiles) < 15:
            tiles.append(tiles[-1] * 0)
        sheet = cv2.vconcat([cv2.hconcat(tiles[index:index + 5]) for index in range(0, 15, 5)])
        path = OUT / f"CASE_{case:02d}_long_trace.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(path)


if __name__ == "__main__":
    main()
