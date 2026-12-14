"""Create a contact sheet for human inspection of frozen E-BARD hits."""

import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np

from evaluate_deepsport_ebard_holdout import ARCHIVE


ROOT = Path(__file__).resolve().parents[1]
SCORE = Path(__file__).with_name("DEEPSPORT_EBARD_FROZEN_SCORE_2026-09-21.json")
OUT = ROOT / "artifacts" / "deepsport_ebard_005_hit_qa.jpg"
THRESHOLD = .05


def main():
    data = json.loads(SCORE.read_text())
    cards = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for row in data["predictions"]:
            if not row["visible"]:
                continue
            hits = [b for b in row["boxes"] if b["confidence"] >= THRESHOLD and
                    math.dist(b["center"], row["gt"]) <= 10]
            if not hits:
                continue
            image = cv2.imdecode(np.frombuffer(archive.read(row["key"] + "_0.png"), np.uint8),
                                 cv2.IMREAD_COLOR)
            x, y = map(lambda v: int(round(v)), row["gt"])
            x0, y0 = max(0, x - 90), max(0, y - 90)
            x1, y1 = min(image.shape[1], x + 90), min(image.shape[0], y + 90)
            crop = image[y0:y1, x0:x1].copy()
            for box in row["boxes"]:
                if box["confidence"] < THRESHOLD:
                    continue
                a, b, c, d = [int(round(v)) for v in box["bbox"]]
                cv2.rectangle(crop, (a - x0, b - y0), (c - x0, d - y0), (0, 0, 255), 2)
            cv2.circle(crop, (x - x0, y - y0), 5, (0, 255, 0), 2)
            card = np.full((230, 280, 3), 255, dtype=np.uint8)
            height, width = crop.shape[:2]
            card[35:35+height, :width] = crop
            top = row["boxes"][0]
            text = f"{row['arena'].split('-')[-1]} top={top['confidence']:.2f} hit={max(h['confidence'] for h in hits):.2f}"
            cv2.putText(card, text, (5, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
            cards.append(card)
    while len(cards) % 4:
        cards.append(np.full_like(cards[0], 255))
    sheet = np.concatenate([np.concatenate(cards[i:i+4], axis=1)
                            for i in range(0, len(cards), 4)], axis=0)
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), sheet)
    print(OUT, len(cards))


if __name__ == "__main__":
    main()
