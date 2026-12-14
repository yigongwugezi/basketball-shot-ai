"""Raw-frame coordinate grids for manual ball-center transcription; no detection."""

from pathlib import Path

import cv2
import numpy as np


CASES = [
    ("IMG_0105", 1257, 1232, (1450, 600, 950, 850)),
    ("IMG_0105", 1682, 1646, (1500, 500, 1000, 900)),
    ("IMG_0105", 2338, 2319, (1550, 650, 1000, 850)),
    ("IMG_0105", 5000, 4956, (1700, 450, 1350, 1000)),
    ("IMG_0115", 5085, 5053, (1500, 600, 1050, 900)),
    ("IMG_0115", 8679, 8675, (1450, 600, 1050, 900)),
    ("IMG_0115", 11685, 11641, (1500, 600, 1100, 900)),
]

root = Path(r"local/data/public_data/trackid3x3_video/Outdoor")
output = Path(__file__).resolve().parents[1] / "artifacts/trackid3x3_shot_review"
output.mkdir(exist_ok=True, parents=True)

for game, marker, release, (x, y, width, height) in CASES:
    cap = cv2.VideoCapture(str(root / f"{game}.MOV"))
    tiles = []
    for offset in (-2, 0, 2, 6):
        index = release + offset
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError((game, index))
        tile = frame[y:y + height, x:x + width].copy()
        if tile.shape[:2] != (height, width):
            raise ValueError((game, index, "crop outside video"))
        for coordinate in range(((x + 99) // 100) * 100, x + width, 100):
            px = coordinate - x
            cv2.line(tile, (px, 0), (px, height), (0, 220, 220), 1)
            cv2.putText(tile, str(coordinate), (px + 3, 58), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 2)
            cv2.putText(tile, str(coordinate), (px + 3, 58), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        for coordinate in range(((y + 99) // 100) * 100, y + height, 100):
            py = coordinate - y
            cv2.line(tile, (0, py), (width, py), (0, 220, 220), 1)
            cv2.putText(tile, str(coordinate), (5, py - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 2)
            cv2.putText(tile, str(coordinate), (5, py - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        cv2.rectangle(tile, (0, 0), (380, 34), (0, 0, 0), -1)
        cv2.putText(tile, f"video {index} / release {offset:+d}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
        tiles.append(tile)
    cap.release()
    sheet = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    target = output / f"{game}_CSVmarker{marker}_ball_center_grid.jpg"
    if not cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 97]):
        raise RuntimeError(target)
    print(target)
