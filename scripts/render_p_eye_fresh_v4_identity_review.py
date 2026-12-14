#!/usr/bin/env python3
"""Render A2/V3/V4 tracks around independently labeled release frames."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = ROOT / "V4_CURRENT_SHOT_IDENTITY_REVIEW"
V4 = "V4_CURRENT_SHOT_IDENTITY_A1_A2"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def track(path: Path) -> dict[int, dict]:
    return {int(row["frame_index"]): row for row in load(path).get("track") or []}


def mark(image, item: dict | None, color: tuple[int, int, int], label: str) -> None:
    if not item or item.get("center_x_px") is None:
        return
    point = round(item["center_x_px"]), round(item["center_y_px"])
    cv2.circle(image, point, 12, color, 3, cv2.LINE_AA)
    cv2.putText(image, label, (point[0] + 9, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load(ROOT / "FRESH_V3_RELEASE_GT_V1.json")
    for label in gt["cases"]:
        if not label["eligible"]:
            continue
        case = int(label["case"])
        release = int(label["release_frame"])
        pred = ROOT / "PREDICTIONS" / f"CASE_{case:02d}"
        tracks = (
            (track(pred / "A2_BASELINE" / "FIRST_PASS_X2_3_A2_IDENTITY.json"), (255, 255, 0), "A2"),
            (track(pred / "V3_GAP_AWARE_TAPNEXT" / "IDENTITY.json"), (255, 0, 255), "V3"),
            (track(pred / V4 / "IDENTITY.json"), (0, 255, 0), "V4"),
        )
        frames = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        tiles = []
        for frame in range(release - 4, release + 7):
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(frames / f"frame_{frame:06d}.jpg")
            for values in tracks:
                mark(image, values[0].get(frame), values[1], values[2])
            image = cv2.resize(image, (384, 216), interpolation=cv2.INTER_AREA)
            cv2.rectangle(image, (0, 0), (150, 22), (0, 0, 0), -1)
            cv2.putText(image, f"f{frame} rel{frame-release:+d}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(image)
        blank = tiles[-1] * 0
        tiles.append(blank)
        sheet = cv2.vconcat([cv2.hconcat(tiles[index:index + 4]) for index in range(0, 12, 4)])
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_A2cyan_V3magenta_V4green.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(OUT / f"CASE_{case:02d}_A2cyan_V3magenta_V4green.jpg")


if __name__ == "__main__":
    main()
