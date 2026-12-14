"""Audit BlurBall cross-source misses on public RacketVision table-tennis clips."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
NAMES = ("match6_000", "match22_001", "match34_000", "match39_000", "match49_000")


def category(row):
    if not row["gt_visible"]:
        return "absent_fp" if row["pred_visible"] else "absent_tn"
    if not row["pred_visible"]:
        return "missed"
    distance = row["distance"]
    if distance < 4:
        return "correct"
    if distance < 8:
        return "offset_4_8"
    if distance < 12:
        return "offset_8_12"
    return "wrong_12_plus"


def crop(frame, point, color, label):
    x, y = map(int, point)
    radius = 95
    pad = cv2.copyMakeBorder(frame, radius, radius, radius, radius, cv2.BORDER_CONSTANT)
    tile = pad[y:y + 2 * radius, x:x + 2 * radius].copy()
    if tile.shape[:2] != (2 * radius, 2 * radius):
        raise ValueError((point, frame.shape))
    cv2.drawMarker(tile, (radius, radius), color, cv2.MARKER_CROSS, 20, 1)
    cv2.putText(tile, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return tile


def main():
    summary = {}
    montage_rows = []
    for name in NAMES:
        data = json.loads((ROOT / f"racketvision_{name}_eval_step3.json").read_text())
        pred = {p["frame"]: p for p in data["predictions"]}
        labels = {}
        with open(data["labels"], encoding="utf-8-sig") as f:
            import csv
            labels = {int(row["Frame"]): row for row in csv.DictReader(f)}
        items = [(row, category(row)) for row in data["rows"]]
        summary[name] = dict(Counter(kind for _, kind in items))
        chosen = {}
        for row, kind in items:
            if kind in ("missed", "offset_4_8", "offset_8_12", "wrong_12_plus", "absent_fp"):
                chosen.setdefault(kind, row)
        selected = {row["frame"]: (kind, row) for kind, row in chosen.items()}
        cap = cv2.VideoCapture(data["video"])
        frame_id = 0
        while selected:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Frame unavailable in {name}: {sorted(selected)}")
            if frame_id in selected:
                kind, row = selected.pop(frame_id)
                gt = labels[frame_id]
                if row["gt_visible"]:
                    gt_tile = crop(frame, (float(gt["X"]), float(gt["Y"])), (0, 0, 255),
                                   f"{name} f{frame_id} {kind} GT")
                else:
                    gt_tile = np.zeros((190, 190, 3), dtype=np.uint8)
                p = pred[frame_id]
                if p["visible"]:
                    pred_tile = crop(frame, (p["x"], p["y"]), (255, 0, 0),
                                     f"pred d={row['distance']:.1f}" if row["distance"] is not None else "pred")
                else:
                    pred_tile = np.zeros((190, 190, 3), dtype=np.uint8)
                montage_rows.append(np.concatenate((gt_tile, pred_tile), axis=1))
            frame_id += 1
        cap.release()
    target = ROOT / "racketvision_error_modes.json"
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    image_path = ROOT / "racketvision_error_examples.png"
    cv2.imwrite(str(image_path), np.concatenate(montage_rows, axis=0))
    print(summary)
    print(target, image_path)


if __name__ == "__main__":
    main()
