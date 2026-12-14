"""Stage one public RacketVision badminton clip for unchanged WASB inference."""

import csv
import sys
from pathlib import Path

import cv2


clip = sys.argv[1]
assert clip in {"match144_000", "match151_000", "match153_000", "match154_000", "match173_000",
                "match140_000", "match141_000", "match142_000", "match143_000", "match145_000"}
source = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/videos")
root = Path("local/data/experiments/RACKETVISION_WASB_PUBLIC_VAL_20261004") / f"{clip}_eval" / "rv_val_badminton"
frames = root / "frame" / clip
labels = root / "csv" / f"{clip}_ball.csv"
frames.mkdir(parents=True, exist_ok=True)
labels.parent.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(str(source / f"{clip}.mp4"))
assert cap.isOpened()
count = 0
while True:
    ok, image = cap.read()
    if not ok:
        break
    path = frames / f"{count:05d}.png"
    if not path.is_file() and not cv2.imwrite(str(path), image):
        raise OSError(path)
    count += 1
cap.release()
assert count == len(list(frames.glob("*.png")))
with labels.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("Frame", "Visibility", "X", "Y"))
    writer.writerows((i, 1, 960, 540) for i in range(count))
print(clip, count, "video frames staged; synthetic CSV is never used for evaluation", flush=True)
