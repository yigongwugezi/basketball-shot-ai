#!/usr/bin/env python3
"""Render prediction-free raw RGB sheets for Fresh V3 ground truth review."""
from __future__ import annotations

import cv2
from pathlib import Path

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = ROOT / "GT_REVIEW_RAW_RGB"
FRAMES = list(range(20, 69, 2))
PRECISE_FRAMES = list(range(30, 51))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for case in range(1, 26):
        source = ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
        tiles = []
        for frame in FRAMES:
            image = cv2.imread(str(source / f"frame_{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(source / f"frame_{frame:06d}.jpg")
            tile = cv2.resize(image, (384, 216), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (105, 25), (0, 0, 0), -1)
            cv2.putText(tile, f"frame {frame}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        blank = tiles[-1] * 0
        while len(tiles) < 25:
            tiles.append(blank.copy())
        rows = [cv2.hconcat(tiles[index:index + 5]) for index in range(0, 25, 5)]
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_f20_f68_step2.jpg"), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])

        precise = []
        for frame in PRECISE_FRAMES:
            image = cv2.imread(str(source / f"frame_{frame:06d}.jpg"))
            crop = image[80:500, 430:1280]
            tile = cv2.resize(crop, (425, 210), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (82, 23), (0, 0, 0), -1)
            cv2.putText(tile, f"f{frame}", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            precise.append(tile)
        rows = [cv2.hconcat(precise[index:index + 7]) for index in range(0, 21, 7)]
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_f30_f50_exact.jpg"), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 96])

        timeline = []
        for frame in range(0, 112, 4):
            image = cv2.imread(str(source / f"frame_{frame:06d}.jpg"))
            tile = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (72, 22), (0, 0, 0), -1)
            cv2.putText(tile, f"f{frame}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            timeline.append(tile)
        rows = [cv2.hconcat(timeline[index:index + 7]) for index in range(0, 28, 7)]
        cv2.imwrite(str(OUT / f"CASE_{case:02d}_timeline_step4.jpg"), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    main()
