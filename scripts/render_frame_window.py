from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an indexed raw-frame window for blind review.")
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--center", required=True, type=int)
    parser.add_argument("--radius", type=int, default=18)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--columns", type=int, default=6)
    parser.add_argument("--crop", nargs=4, type=float, metavar=("X", "Y", "W", "H"),
                        help="Normalized crop rectangle for inspecting distant players")
    args = parser.parse_args()
    if args.crop:
        x, y, width, height = args.crop
        if not (0 <= x < 1 and 0 <= y < 1 and width > 0 and height > 0
                and x + width <= 1 and y + height <= 1):
            parser.error("--crop must be a rectangle inside the frame")

    capture = cv2.VideoCapture(str(args.video))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        raise RuntimeError(f"Unreadable video: {args.video}")
    indices = range(max(0, args.center - args.radius), min(count, args.center + args.radius + 1), args.step)
    tiles = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue
        if args.crop:
            frame_height, frame_width = frame.shape[:2]
            frame = frame[int(y * frame_height):int((y + height) * frame_height),
                          int(x * frame_width):int((x + width) * frame_width)]
        frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        cv2.rectangle(frame, (0, 0), (72, 25), (0, 0, 0), -1)
        cv2.putText(frame, f"f{index}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 255, 160), 1, cv2.LINE_AA)
        tiles.append(frame)
    capture.release()
    if not tiles:
        raise RuntimeError("No frames decoded")
    blank = np.zeros_like(tiles[0])
    tiles.extend(blank.copy() for _ in range((-len(tiles)) % args.columns))
    sheet = np.vstack([np.hstack(tiles[start:start + args.columns]) for start in range(0, len(tiles), args.columns)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Could not write {args.output}")
    print(args.output)


if __name__ == "__main__":
    main()
