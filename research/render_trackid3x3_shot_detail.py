"""Render cropped raw-video frames for close manual shot review; no model overlays."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("game")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--step", type=int, default=3)
    args = parser.parse_args()
    video = Path(r"local/data/public_data/trackid3x3_video/Outdoor") / f"{args.game}.MOV"
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    selected = set(range(args.start, args.end + 1, args.step))
    tiles = []
    for index in range(args.start, args.end + 1):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"decode failed at {index}")
        if index not in selected:
            continue
        court = frame[550:1750, 350:3250]
        tile = cv2.resize(court, (1160, 480), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (210, 38), (0, 0, 0), -1)
        cv2.putText(tile, f"video frame {index}", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
        tiles.append(tile)
    cap.release()
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    output = Path(__file__).resolve().parents[1] / "artifacts/trackid3x3_shot_review"
    output.mkdir(exist_ok=True, parents=True)
    target = output / f"{args.game}_{args.start}_{args.end}_step{args.step}.jpg"
    cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(target)


if __name__ == "__main__":
    main()
