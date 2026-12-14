#!/usr/bin/env python3
"""Render sealed A2/V3 tracks against independently frozen release frames."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = ROOT / "SCORING_REVIEW_AFTER_GT_FREEZE"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def by_frame(payload: dict) -> dict[int, dict]:
    return {int(row["frame_index"]): row for row in payload.get("track") or []}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load(ROOT / "FRESH_V3_RELEASE_GT_V1.json")
    for row in gt["cases"]:
        if not row["eligible"]:
            continue
        case = int(row["case"])
        release = int(row["release_frame"])
        frames = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        a2 = by_frame(load(ROOT / "PREDICTIONS" / f"CASE_{case:02d}" / "A2_BASELINE" / "FIRST_PASS_X2_3_A2_IDENTITY.json"))
        v3 = by_frame(load(ROOT / "PREDICTIONS" / f"CASE_{case:02d}" / "V3_GAP_AWARE_TAPNEXT" / "IDENTITY.json"))
        tiles = []
        for frame in range(release - 1, release + 7):
            image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(frame)
            for track, color, name in ((a2, (255, 255, 0), "A2"), (v3, (255, 0, 255), "V3")):
                item = track.get(frame)
                if item is None:
                    continue
                point = (round(item["center_x_px"]), round(item["center_y_px"]))
                cv2.circle(image, point, 13, color, 3)
                cv2.putText(image, name, (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
            tile = cv2.resize(image, (426, 240), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (150, 25), (0, 0, 0), -1)
            cv2.putText(tile, f"f{frame} rel{frame-release:+d}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        sheet = cv2.vconcat([cv2.hconcat(tiles[:4]), cv2.hconcat(tiles[4:])])
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_A2_cyan_V3_magenta.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96])


if __name__ == "__main__":
    main()
