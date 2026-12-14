"""Diagnostic release-frame crops for the frozen external detector comparison."""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from freeze_batch29_external_ball_inputs import ROOT, GT


HERE = Path(__file__).parent
SCORE = HERE / "BATCH29_EXTERNAL_BALL_DETECTOR_SCORE_2026-09-21.json"
OUT = HERE.parent / "artifacts" / "batch29_external_release_f0_qa.jpg"
COLORS = {"coco_yolo11n": (255, 0, 0), "ebard_yolov8n": (255, 180, 0),
          "deepsport_arena_yolo11n": (0, 0, 255)}


def main():
    score = json.loads(SCORE.read_text())
    labels = {row["annotation_id"]: row for row in json.loads(GT.read_text(encoding="utf-8"))}
    rows = {name: {row["annotation_id"]: row for row in run["predictions"]}
            for name, run in score["runs"].items()}
    cards = []
    for annotation_id, label in labels.items():
        if label["relative_to_release_frames"] != 0 or label["ball_visible"] is not True:
            continue
        image = cv2.imread(str(ROOT / label["image"]))
        x, y = map(lambda value: int(round(value)), label["gt_center_xy"])
        half = 85
        x0, y0 = max(0, x-half), max(0, y-half)
        x1, y1 = min(image.shape[1], x+half), min(image.shape[0], y+half)
        crop = image[y0:y1, x0:x1].copy()
        cv2.circle(crop, (x-x0, y-y0), 5, (0, 255, 0), 2)
        hits = []
        for name in COLORS:
            row = rows[name][annotation_id]
            top = next((box for box in row["boxes"] if box["confidence"] >= .15), None)
            hit = bool(top and math.dist(row["gt_center_xy"], top["center"]) <= row["gt_apparent_diameter_px"])
            hits.append(name[0].upper() if hit else "-")
            if top:
                a, b, c, d = [int(round(value)) for value in top["bbox"]]
                cv2.rectangle(crop, (a-x0, b-y0), (c-x0, d-y0), COLORS[name], 2)
        card = np.full((215, 185, 3), 255, dtype=np.uint8)
        card[38:38+crop.shape[0], :crop.shape[1]] = crop
        short = label["source_group"].split("_")[-1]
        cv2.putText(card, f"E{label['event_index']:02d} {short} {''.join(hits)}", (4, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
        cards.append(card)
    while len(cards) % 4:
        cards.append(np.full_like(cards[0], 255))
    sheet = np.concatenate([np.concatenate(cards[i:i+4], axis=1) for i in range(0, len(cards), 4)], axis=0)
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), sheet)
    print(OUT, len([row for row in labels.values() if row["relative_to_release_frames"] == 0]))


if __name__ == "__main__":
    main()
