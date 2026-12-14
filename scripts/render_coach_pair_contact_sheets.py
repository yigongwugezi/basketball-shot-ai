from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def render(source: Path, output: Path, step: float) -> int:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    frames = []
    for second in np.arange(0, duration, step):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(second * 1000))
        ok, frame = cap.read()
        if not ok:
            continue
        height, width = frame.shape[:2]
        thumb_width = 480
        thumb = cv2.resize(frame, (thumb_width, round(height * thumb_width / width)))
        cv2.rectangle(thumb, (0, 0), (130, 34), (255, 255, 255), -1)
        cv2.putText(thumb, f"{second:.1f}s", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
        frames.append(thumb)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {source}")
    output.mkdir(parents=True, exist_ok=True)
    per_page, columns = 24, 4
    pages = 0
    for offset in range(0, len(frames), per_page):
        page_frames = frames[offset : offset + per_page]
        cell_height = max(frame.shape[0] for frame in page_frames)
        rows = math.ceil(len(page_frames) / columns)
        sheet = np.full((rows * cell_height, columns * 480, 3), 255, dtype=np.uint8)
        for index, frame in enumerate(page_frames):
            row, column = divmod(index, columns)
            sheet[row * cell_height : row * cell_height + frame.shape[0], column * 480 : (column + 1) * 480] = frame
        pages += 1
        target = output / f"{source.stem}_new_{pages}.jpg"
        if not cv2.imwrite(str(target), sheet):
            raise RuntimeError(f"Cannot write {target}")
    return pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("bvid", nargs="+")
    parser.add_argument("--step", type=float, default=5.0)
    args = parser.parse_args()
    total = 0
    for bvid in args.bvid:
        pages = render(args.source_dir / f"{bvid}.mp4", args.output_dir, args.step)
        total += pages
        print(f"{bvid}: {pages} sheet(s)")
    assert total >= len(args.bvid)


if __name__ == "__main__":
    main()
