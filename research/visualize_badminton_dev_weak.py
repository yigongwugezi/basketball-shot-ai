"""Review public match7 first-clip weak candidates with adjacent raw frames."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np


root = Path("local/research/WASB_BADMINTON_DEV_20261003")
frame_dir = root / "datasets/badminton/match7/frame/1_02_01"
labels = list(csv.DictReader((root / "datasets/badminton/match7/csv/1_02_01_ball.csv").open(encoding="utf-8-sig")))
base = json.loads((root / "match7_clip1_thr05_predictions.json").read_text())
weak = json.loads((root / "match7_clip1_thr03_predictions.json").read_text())
assert len(labels) == len(base) == len(weak) == 648

tiles = []
for i, (old, new, raw) in enumerate(zip(base, weak, labels)):
    xy = new["pred_xy"]
    if old["pred_xy"] is not None or xy is None:
        continue
    gt = new["gt_xy"]
    assert (int(raw["Visibility"]) == 1) == (gt is not None)
    if gt is None:
        category, color = "absent", (255, 170, 50)
    elif np.linalg.norm(np.array(xy) - gt) < 4:
        category, color = "correct", (70, 200, 70)
    else:
        category, color = "wrong", (70, 70, 220)
    x, y = (int(round(v)) for v in xy)
    for offset in (-1, 0, 1):
        path = frame_dir / f"{max(0, min(i + offset, 647)):05d}.png"
        image = cv2.imread(str(path))
        assert image is not None, path
        padded = cv2.copyMakeBorder(image, 32, 32, 32, 32, cv2.BORDER_CONSTANT)
        crop = padded[y:y + 64, x:x + 64]
        assert crop.shape[:2] == (64, 64)
        tile = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(tile, (96, 96), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
        cv2.rectangle(tile, (0, 0), (191, 191), color, 3)
        cv2.putText(tile, f"{i:03d} {category} {offset:+d}", (5, 183),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        tiles.append(tile)

canvas = np.zeros((len(tiles) // 3 * 192, 3 * 192, 3), dtype=np.uint8)
for i, tile in enumerate(tiles):
    row, col = divmod(i, 3)
    canvas[row * 192:(row + 1) * 192, col * 192:(col + 1) * 192] = tile
path = root / "match7_clip1_weak_temporal_contact_sheet.png"
assert cv2.imwrite(str(path), canvas)
print(path, "weak candidates", len(tiles) // 3)
