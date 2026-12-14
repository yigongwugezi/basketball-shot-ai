"""Diagnostic crops for new CAEN game trained-model predictions."""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from evaluate_deepsportradar_caen_detectors import ROOT


HERE = Path(__file__).parent
SCORE = HERE / "DEEPSPORT_ARENA_TRAINED_NEW_CAEN_SCORE_2026-09-21.json"
OUT = HERE.parent / "artifacts" / "deepsport_arena_trained_new_caen_015_qa.jpg"


def main():
    cards = []
    for row in json.loads(SCORE.read_text())["predictions"]:
        image = cv2.imread(str(ROOT / (row["key"] + "_0.png")))
        x, y = [int(round(value)) for value in row["gt"]]
        half = 90
        x0, y0, x1, y1 = max(0, x-half), max(0, y-half), min(image.shape[1], x+half), min(image.shape[0], y+half)
        patch = image[y0:y1, x0:x1].copy()
        cv2.circle(patch, (x-x0, y-y0), 5, (0, 255, 0), 2)
        top = next((box for box in row["boxes"] if box["confidence"] >= .15), None)
        if top:
            a, b, c, d = [int(round(v)) for v in top["bbox"]]
            cv2.rectangle(patch, (a-x0, b-y0), (c-x0, d-y0), (0, 0, 255), 2)
        hit = bool(row["visible"] and top and math.dist(row["gt"], top["center"]) <= 10)
        label = f"{'HIT' if hit else 'MISS'} conf={top['confidence']:.2f}" if top else "NONE"
        if not row["visible"]:
            label = "INVISIBLE " + label
        card = np.full((220, 200, 3), 255, dtype=np.uint8)
        card[35:35+patch.shape[0], :patch.shape[1]] = patch
        cv2.putText(card, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 0, 0), 1)
        cards.append(card)
    sheet = np.concatenate([np.concatenate(cards[i:i+5], axis=1) for i in range(0, len(cards), 5)], axis=0)
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), sheet)
    print(OUT)


if __name__ == "__main__":
    main()
