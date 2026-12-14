"""Contact sheet for public tennis game7 weak WASB candidates (diagnostic only)."""

import json
from pathlib import Path

import cv2
import numpy as np


root = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/tennis/game7")
out = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
low = json.loads((out / "tennis_game7_thr03_with_predictions.json").read_text())
high = json.loads((out / "tennis_game7_thr05_with_predictions.json").read_text())
paths = []
for clip in sorted(root.iterdir()):
    if clip.is_dir():
        frames = sorted(clip.glob("*.jpg"))
        paths.extend(frames[:len(frames) // 3 * 3])
assert len(paths) == len(low) == len(high)

tiles = []
counts = {"correct": 0, "wrong_location": 0, "no_ball": 0}
for i, (file, weak, base) in enumerate(zip(paths, low, high)):
    xy = weak["pred_xy"]
    if base["pred_xy"] is not None or xy is None:
        continue
    gt = weak["gt_xy"]
    if gt is None:
        category, color = "no_ball", (255, 170, 50)
    elif np.linalg.norm(np.array(xy) - np.array(gt)) < 4:
        category, color = "correct", (70, 200, 70)
    else:
        category, color = "wrong_location", (70, 70, 220)
    counts[category] += 1
    frame = cv2.imread(str(file))
    assert frame is not None, file
    x, y = map(lambda v: int(round(v)), xy)
    padded = cv2.copyMakeBorder(frame, 32, 32, 32, 32, cv2.BORDER_CONSTANT)
    crop = padded[y + 16:y + 48, x + 16:x + 48]
    assert crop.shape[:2] == (32, 32), (file, xy, crop.shape)
    tile = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(tile, (64, 64), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
    cv2.rectangle(tile, (0, 0), (127, 127), color, 3)
    cv2.putText(tile, f"{file.parent.name}/{file.stem} {category[:1]}", (3, 122),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
    tiles.append(tile)

cols = 8
rows = (len(tiles) + cols - 1) // cols
canvas = np.zeros((rows * 128, cols * 128, 3), dtype=np.uint8)
for i, tile in enumerate(tiles):
    y, x = divmod(i, cols)
    canvas[y * 128:(y + 1) * 128, x * 128:(x + 1) * 128] = tile
destination = Path("local/research/WASB_BADMINTON_DEV_20261003/tennis_game7_weak_contact_sheet.png")
assert cv2.imwrite(str(destination), canvas)
print(destination, counts, "tiles", len(tiles))
