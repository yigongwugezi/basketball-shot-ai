#!/usr/bin/env python3
"""Render representative sealed A2 versus V3 fresh-exam videos."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = ROOT / "DEMO_VIDEOS"
CASES = {2: "STATIC_FALSE_LOCK", 8: "IDENTITY_OK_RELEASE_WRONG", 11: "V3_SUCCESS"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def track(path: Path) -> dict[int, dict]:
    return {int(row["frame_index"]): row for row in load(path).get("track") or []}


def point(image, row, color, label) -> None:
    if not row:
        return
    xy = (round(row["center_x_px"]), round(row["center_y_px"]))
    cv2.circle(image, xy, 15, color, 3, cv2.LINE_AA)
    cv2.putText(image, label, (xy[0] + 16, xy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {row["case"]: row for row in load(ROOT / "FRESH_V3_RELEASE_GT_V1.json")["cases"]}
    for case, verdict in CASES.items():
        pred = ROOT / "PREDICTIONS" / f"CASE_{case:02d}"
        a2 = track(pred / "A2_BASELINE" / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        v3 = track(pred / "V3_GAP_AWARE_TAPNEXT" / "IDENTITY.json")
        result = load(pred / "V3_GAP_AWARE_TAPNEXT" / "RESULT.json")
        frames = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        first = cv2.imread(str(frames / "frame_000000.jpg"))
        height, width = first.shape[:2]
        output = OUT / f"CASE_{case:02d}_{verdict}_A2_cyan_V3_magenta.mp4"
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
        for frame in range(112):
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            point(image, a2.get(frame), (255, 255, 0), "A2")
            point(image, v3.get(frame), (255, 0, 255), "V3")
            release = gt[case]["release_frame"]
            phase = "PRE-RELEASE" if frame < release else "RELEASE/FLIGHT"
            cv2.rectangle(image, (0, 0), (width, 64), (0, 0, 0), -1)
            cv2.putText(image, f"CASE {case:02d}  {verdict}  frame {frame}  GT release {release}  {phase}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, f"A2 cyan | V3 magenta | V3 strict {result['v3']['strict_release_frame']} | TF {result['v3']['a2_gate']['status']}", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .54, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(image)
        writer.release()
        print(output)


if __name__ == "__main__":
    main()
