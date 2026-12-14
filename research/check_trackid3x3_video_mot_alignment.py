"""Render source MOT boxes over neighboring decoded video frames for alignment QA."""

import argparse
from pathlib import Path

import cv2
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("game", nargs="?", default="IMG_0105")
parser.add_argument("mot_frame", nargs="?", type=int, default=1)
args = parser.parse_args()
root = Path(r"local/data/public_data")
game = args.game
video = root / "trackid3x3_video/Outdoor" / f"{game}.MOV"
mot = root / "source_repos/trackid3x3/ground_truth/Outdoor/MOT" / f"{game}.txt"
rows = []
with mot.open() as source:
    for line in source:
        values = line.strip().split(",")
        if int(values[0]) < args.mot_frame:
            continue
        if int(values[0]) != args.mot_frame:
            break
        rows.append(values)

cap = cv2.VideoCapture(str(video))
tiles = []
for index in range(max(0, args.mot_frame - 2), args.mot_frame + 2):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(index)
    for row in rows:
        _, player, x, y, w, h, *_ = row
        x, y, w, h = map(float, (x, y, w, h))
        cv2.rectangle(frame, (round(x), round(y)), (round(x+w), round(y+h)), (0, 255, 0), 4)
        cv2.putText(frame, player, (round(x), round(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
    cv2.putText(frame, f"video index {index}, MOT frame {args.mot_frame}", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
    tiles.append(cv2.resize(frame[800:1550, 700:2900], (1100, 375)))
cap.release()
while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
out = Path(__file__).resolve().parents[1] / f"artifacts/trackid3x3_shot_review/{game}_MOT{args.mot_frame}_alignment.jpg"
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]))
print(out)
