"""Render a native-pixel, raw-video crop at every frame in a selected interval."""

import argparse
from pathlib import Path

import cv2
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("game")
parser.add_argument("first", type=int)
parser.add_argument("last", type=int)
parser.add_argument("x", type=int)
parser.add_argument("y", type=int)
parser.add_argument("width", type=int)
parser.add_argument("height", type=int)
args = parser.parse_args()
video = Path(r"local/data/public_data/trackid3x3_video/Outdoor") / f"{args.game}.MOV"
cap = cv2.VideoCapture(str(video))
cap.set(cv2.CAP_PROP_POS_FRAMES, args.first)
tiles = []
for frame_index in range(args.first, args.last + 1):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(frame_index)
    tile = frame[args.y:args.y + args.height, args.x:args.x + args.width].copy()
    if tile.shape[:2] != (args.height, args.width):
        raise ValueError("crop outside video")
    cv2.rectangle(tile, (0, 0), (150, 36), (0, 0, 0), -1)
    cv2.putText(tile, str(frame_index), (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    tiles.append(tile)
cap.release()
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
output = Path(__file__).resolve().parents[1] / "artifacts/trackid3x3_shot_review"
output.mkdir(exist_ok=True, parents=True)
target = output / f"{args.game}_{args.first}_{args.last}_release_strip.jpg"
cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(target)
