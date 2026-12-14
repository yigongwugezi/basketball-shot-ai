#!/usr/bin/env python3
"""Render all frozen X1 candidates in an arbitrary benchmark frame window."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--x1", type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    x1_path = args.x1 or args.benchmark / "eval" / "A2_BASELINE" / "FIRST_PASS_X1.json"
    x1 = json.loads(x1_path.read_text(encoding="utf-8"))
    pools = {int(row["frame_index"]): row.get("candidates") or [] for row in x1.get("diagnostics") or []}
    selected = {int(row["frame_index"]): row.get("observation_id") for row in x1.get("track") or []}
    frames, crops = [], []
    for frame in range(args.start, args.end + 1):
        image = cv2.imread(str(args.benchmark / "frames" / f"frame_{frame:06d}.jpg"))
        if image is None:
            continue
        for index, candidate in enumerate(pools.get(frame, [])):
            x, y = round(candidate["center_x_px"]), round(candidate["center_y_px"])
            chosen = candidate["observation_id"] == selected.get(frame)
            color = (0, 255, 255) if chosen else (255, 160, 0)
            cv2.circle(image, (x, y), max(5, round(float(candidate.get("short_side_px") or 8) / 2)), color, 2)
            cv2.putText(image, f"{index}:{candidate['observation_id']}", (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)
            radius = max(24, round(float(candidate.get("short_side_px") or 8) * 4))
            raw = cv2.imread(str(args.benchmark / "frames" / f"frame_{frame:06d}.jpg"))
            crop = raw[max(0, y - radius):min(raw.shape[0], y + radius), max(0, x - radius):min(raw.shape[1], x + radius)]
            if crop.size:
                crop = cv2.resize(crop, (128, 128))
                cv2.putText(crop, f"f{frame} {index}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
                crops.append(crop)
        cv2.putText(image, f"frame {frame}; cyan=X1 winner", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        frames.append(cv2.resize(image, (426, 240)))
    args.output.mkdir(parents=True, exist_ok=True)
    columns = 4
    while len(frames) % columns:
        frames.append(np.zeros_like(frames[0]))
    cv2.imwrite(str(args.output / "ALL_CANDIDATES.jpg"), cv2.vconcat([
        cv2.hconcat(frames[index:index + columns]) for index in range(0, len(frames), columns)
    ]))
    if crops:
        columns = 10
        while len(crops) % columns:
            crops.append(np.zeros_like(crops[0]))
        cv2.imwrite(str(args.output / "CANDIDATE_CROPS.jpg"), cv2.vconcat([
            cv2.hconcat(crops[index:index + columns]) for index in range(0, len(crops), columns)
        ]))
    print(json.dumps({"frames": args.end - args.start + 1, "candidate_crops": len(crops)}))


if __name__ == "__main__":
    main()
