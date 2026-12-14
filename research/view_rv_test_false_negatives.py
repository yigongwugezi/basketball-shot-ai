"""Contact sheet of public test GT crops for qualitative failure inspection."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
SOURCE = ROOT / "balltrack_dark_official_test.json"
OUTPUT = ROOT / "balltrack_test_fn_gt_centered_crops.png"


def main():
    clips = json.loads(SOURCE.read_text(encoding="utf-8"))["clips"]
    tiles = []
    for name, clip in clips.items():
        misses = [row for row in clip["details"] if row["gt"][0] and row["official"] is None]
        if not misses:
            continue
        cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
        assert cap.isOpened()
        for row in misses:
            fid = row["frame"]
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ok, image = cap.read()
            assert ok
            x, y = map(round, row["gt"][1:])
            image = cv2.copyMakeBorder(image, 48, 48, 48, 48, cv2.BORDER_CONSTANT)
            crop = image[y:y + 96, x:x + 96]
            assert crop.shape == (96, 96, 3)
            crop = cv2.resize(crop, (288, 288), interpolation=cv2.INTER_NEAREST)
            tile = np.zeros((316, 288, 3), dtype=np.uint8)
            tile[:288] = crop
            cv2.putText(tile, f"{name} frame {fid}", (5, 306), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
            tiles.append(tile)
        cap.release()
    assert len(tiles) == 19
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    assert cv2.imwrite(str(OUTPUT), sheet)
    print(OUTPUT)


if __name__ == "__main__":
    main()
