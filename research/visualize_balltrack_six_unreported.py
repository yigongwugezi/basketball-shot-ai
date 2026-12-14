"""Show original public frames where BallTrack and motion candidates both miss."""

import csv
import json
from pathlib import Path

import cv2


CLIP = "match151_000"
FRAMES = (13, 27, 32, 60, 206, 215)
FRAME_DIR = Path("local/data/experiments/RACKETVISION_WASB_PUBLIC_VAL_20261004/rv_val_badminton/frame") / CLIP
LABEL = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels") / f"{CLIP}_ball.csv"
PRED = Path("local/workspace/research_tmp/balltrack_top5_oracle.json")
OUT = Path("local/workspace/research_tmp/balltrack_match151_six_unreported_contact.png")


def main():
    gt = {int(r["Frame"]): r for r in csv.DictReader(LABEL.open(newline=""))}
    pred = json.loads(PRED.read_text(encoding="utf-8"))["clips"][CLIP]["frames"]
    tiles = []
    for frame in FRAMES:
        image = cv2.imread(str(FRAME_DIR / f"{frame:05}.png"))
        assert image is not None
        x, y = round(float(gt[frame]["X"])), round(float(gt[frame]["Y"]))
        assert int(gt[frame]["Visibility"]) == 1
        padded = cv2.copyMakeBorder(image, 96, 96, 96, 96, cv2.BORDER_CONSTANT)
        crop = padded[y:y + 192, x:x + 192].copy()
        raw = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(crop, (96, 96), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
        px, py = pred[str(frame)]["official_xy"]
        if abs(px - x) < 96 and abs(py - y) < 96:
            cv2.drawMarker(crop, (96 + px - x, 96 + py - y), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
        tile = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"f={frame} GT=({x},{y}) pred=({px},{py})", (4, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(cv2.vconcat([tile, raw]))
    sheet = cv2.hconcat(tiles)
    assert cv2.imwrite(str(OUT), sheet)
    print(OUT)


if __name__ == "__main__":
    main()
