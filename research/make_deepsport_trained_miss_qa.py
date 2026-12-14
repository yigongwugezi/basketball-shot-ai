"""Show target and selected wrong-candidate crops from frozen heldout score."""

import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np

from evaluate_deepsport_arena_trained_holdout import ARCHIVE


ROOT = Path(__file__).resolve().parents[1]
SCORE = Path(__file__).with_name("DEEPSPORT_ARENA_TRAINED_HOLDOUT_FROZEN_SCORE_2026-09-21.json")
OUT = ROOT / "artifacts" / "deepsport_arena_trained_015_wrong_top_qa.jpg"


def crop(image, center, half=70):
    x, y = [int(round(value)) for value in center]
    out = np.full((half * 2, half * 2, 3), 240, dtype=np.uint8)
    x0, y0 = max(0, x - half), max(0, y - half)
    x1, y1 = min(image.shape[1], x + half), min(image.shape[0], y + half)
    if x1 > x0 and y1 > y0:
        out[y0-(y-half):y1-(y-half), x0-(x-half):x1-(x-half)] = image[y0:y1, x0:x1]
    return out


def main():
    rows = json.loads(SCORE.read_text())["predictions"]
    cards = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for row in rows:
            if not row["visible"]:
                continue
            top = next((box for box in row["boxes"] if box["confidence"] >= .15), None)
            if top is None or math.dist(row["gt"], top["center"]) <= 10:
                continue
            image = cv2.imdecode(np.frombuffer(archive.read(row["key"] + "_0.png"), np.uint8),
                                 cv2.IMREAD_COLOR)
            left = crop(image, row["gt"])
            right = crop(image, top["center"])
            cv2.circle(left, (70, 70), 5, (0, 255, 0), 2)
            a, b, c, d = top["bbox"]
            x, y = top["center"]
            cv2.rectangle(right, (int(round(a-x+70)), int(round(b-y+70))),
                          (int(round(c-x+70)), int(round(d-y+70))), (0, 0, 255), 2)
            card = np.full((180, 290, 3), 255, dtype=np.uint8)
            card[35:175, :140] = left
            card[35:175, 150:290] = right
            label = f"{row['arena'].split('-')[-1]} conf={top['confidence']:.2f} err={math.dist(row['gt'],top['center']):.0f}"
            cv2.putText(card, label, (3, 23), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
            cards.append(card)
    while len(cards) % 2:
        cards.append(np.full_like(cards[0], 255))
    sheet = np.concatenate([np.concatenate(cards[i:i+2], axis=1)
                            for i in range(0, len(cards), 2)], axis=0)
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), sheet)
    print(OUT, len(rows), len(cards))


if __name__ == "__main__":
    main()
