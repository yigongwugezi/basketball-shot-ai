#!/usr/bin/env python3
"""Render three-frame, prediction-free review sheets for mined shot proposals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    rows = payload["candidates"]
    if args.ids:
        wanted = set(args.ids)
        rows = [row for row in rows if row["candidate_id"] in wanted]
        if len(rows) != len(wanted):
            raise ValueError("One or more requested candidate ids were not found")
    source = Path(payload["source"]["absolute_path"])
    fps = float(payload["source"]["fps"])
    capture = cv2.VideoCapture(str(source))
    args.output.mkdir(parents=True, exist_ok=True)
    tiles = []
    for row in rows:
        panels = []
        offsets = np.linspace(-1.3, 2.2, args.samples)
        panel_width, panel_height = ((213, 120) if args.samples == 3 else (170, 96))
        for offset in offsets:
            frame = max(0, round((row["proposal_peak_time"] + offset) * fps))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok:
                image = np.zeros((480, 852, 3), dtype=np.uint8)
            panels.append(cv2.resize(image, (panel_width, panel_height)))
        tile = cv2.hconcat(panels)
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 23), (0, 0, 0), -1)
        cv2.putText(tile, f'{row["candidate_id"]}  t={row["proposal_peak_time"]:.2f}s',
                    (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    capture.release()
    blank = np.zeros_like(tiles[0])
    page_count = 0
    columns = 3 if args.samples == 3 else 2
    per_page = columns * 9
    for start in range(0, len(tiles), per_page):
        page = tiles[start:start + per_page]
        page += [blank] * (per_page - len(page))
        sheet = cv2.vconcat([cv2.hconcat(page[i:i + columns]) for i in range(0, per_page, columns)])
        page_count += 1
        if not cv2.imwrite(str(args.output / f"PROPOSAL_REVIEW_{page_count:02d}.jpg"), sheet):
            raise RuntimeError("Could not write review sheet")
    assert page_count == (len(rows) + per_page - 1) // per_page
    print(json.dumps({"proposals": len(rows), "pages": page_count, "p_eye_output_used": False}))


if __name__ == "__main__":
    main()
