#!/usr/bin/env python3
"""Render prediction-free, shooter-centered review sheets for mined proposals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import cv2
import numpy as np
from ultralytics import YOLO


def person_crop(image: np.ndarray, result: object) -> np.ndarray:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return image
    rows = [xyxy for xyxy, cls in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist()) if int(cls) == 0]
    if not rows:
        return image
    x1, y1, x2, y2 = max(rows, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    height, width = image.shape[:2]
    side = max(x2 - x1, y2 - y1) * 2.1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left, top = max(0, round(cx - side / 2)), max(0, round(cy - side / 2))
    right, bottom = min(width, round(cx + side / 2)), min(height, round(cy + side / 2))
    return image[top:bottom, left:right] if right > left and bottom > top else image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pose-model", type=Path, default=Path("yolo11n-pose.pt"))
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--before", type=float, default=1.0)
    parser.add_argument("--after", type=float, default=1.0)
    parser.add_argument("--local-start", type=int)
    parser.add_argument("--local-end", type=int)
    parser.add_argument("--panel-size", type=int, default=220)
    args = parser.parse_args()

    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    rows = payload["candidates"]
    if args.ids:
        wanted = set(args.ids)
        rows = [row for row in rows if row["candidate_id"] in wanted]
        if len(rows) != len(wanted):
            raise ValueError("One or more requested candidate ids were not found")
    if (args.local_start is None) != (args.local_end is None):
        raise ValueError("--local-start and --local-end must be provided together")
    offsets = np.linspace(-args.before, args.after, args.samples)
    source = Path(payload["source"]["absolute_path"])
    fps = float(payload["source"]["fps"])
    capture = cv2.VideoCapture(str(source))
    model = YOLO(str(args.pose_model))
    args.output.mkdir(parents=True, exist_ok=True)
    tiles = []
    for row in rows:
        frames = []
        if args.local_start is not None:
            frame_offsets = [
                (local_frame, (int(row["clip_start_frame"]) + local_frame - int(row["proposal_peak_frame"])) / fps)
                for local_frame in range(args.local_start, args.local_end + 1)
            ]
        else:
            frame_offsets = [
                (round((float(row["proposal_peak_time"]) + offset) * fps) - int(row["clip_start_frame"]), float(offset))
                for offset in offsets
            ]
        for local_frame, offset in frame_offsets:
            frame_index = max(0, int(row["clip_start_frame"]) + local_frame)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, image = capture.read()
            if not ok:
                image = np.zeros((480, 852, 3), dtype=np.uint8)
            result = model.predict(image, imgsz=640, conf=0.25, verbose=False, device="cpu")[0]
            crop = person_crop(image, result)
            panel = cv2.resize(crop, (args.panel_size, args.panel_size))
            cv2.putText(
                panel,
                f"local f{local_frame} / src f{frame_index} / {offset:+.2f}s",
                (5, args.panel_size - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                .31,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            frames.append(panel)
        tile = cv2.hconcat(frames)
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 25), (0, 0, 0), -1)
        cv2.putText(tile, f'{row["candidate_id"]}  peak={row["proposal_peak_time"]:.2f}s  score={row["proposal_score"]:.3f}',
                    (7, 18), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    capture.release()

    blank = np.zeros_like(tiles[0])
    rows_per_page = 6
    for page_index, start in enumerate(range(0, len(tiles), rows_per_page), 1):
        page = tiles[start:start + rows_per_page]
        page += [blank] * (rows_per_page - len(page))
        path = args.output / f"PERSON_PROPOSAL_REVIEW_{page_index:02d}.jpg"
        if not cv2.imwrite(str(path), cv2.vconcat(page)):
            raise RuntimeError(f"Could not write {path}")
    print(json.dumps({"proposals": len(tiles), "pages": (len(tiles) + rows_per_page - 1) // rows_per_page,
                      "p_eye_output_used": False}))


if __name__ == "__main__":
    main()
