"""Frozen original-author arena holdout for one source-isolated trained model."""

import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/deepsport-v8.zip")
ARCHIVE_SHA = "306ed1df96eb81e92d61c6620dee47ba1e818d2d68d2b1c152fd2754f4462a9c"
RUN = Path(r"local/data/experiments/DEEPSPORT_ARENA_SUPERVISED_V1/training/yolo11n_1280_adamw_seed42")
OUTPUT = Path(__file__).with_name("DEEPSPORT_ARENA_TRAINED_HOLDOUT_FROZEN_SCORE_2026-09-21.json")
HELDOUT = {"KS-FR-CAEN", "KS-FR-LIMOGES", "KS-FR-ROANNE"}
THRESHOLDS = (.05, .15, .25)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summary(rows, threshold):
    per_arena = {}
    for arena in sorted(HELDOUT):
        subset = [r for r in rows if r["arena"] == arena]
        visible = [r for r in subset if r["visible"]]
        invisible = [r for r in subset if not r["visible"]]
        top = [(r, next((b for b in r["boxes"] if b["confidence"] >= threshold), None))
               for r in visible]
        per_arena[arena] = {
            "visible": len(visible), "invisible": len(invisible),
            "visible_with_candidate": sum(b is not None for _, b in top),
            "top1_within_10px": sum(b is not None and math.dist(r["gt"], b["center"]) <= 10
                                      for r, b in top),
            "top1_within_20px": sum(b is not None and math.dist(r["gt"], b["center"]) <= 20
                                      for r, b in top),
            "any_candidate_within_10px": sum(any(b["confidence"] >= threshold and
                                               math.dist(r["gt"], b["center"]) <= 10
                                               for b in r["boxes"]) for r in visible),
            "invisible_withheld": sum(not any(b["confidence"] >= threshold for b in r["boxes"])
                                      for r in invisible),
            "candidate_boxes": sum(sum(b["confidence"] >= threshold for b in r["boxes"])
                                   for r in subset),
        }
    fields = ("visible", "invisible", "visible_with_candidate", "top1_within_10px",
              "top1_within_20px", "any_candidate_within_10px", "invisible_withheld",
              "candidate_boxes")
    totals = {field: sum(v[field] for v in per_arena.values()) for field in fields}
    totals["arena_macro_10px_recall"] = statistics.mean(
        v["top1_within_10px"] / v["visible"] for v in per_arena.values() if v["visible"])
    return {"totals": totals, "per_arena": per_arena}


def main():
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("archive hash changed")
    training = json.loads((RUN / "research_summary.json").read_text())
    weight = RUN / "weights" / "best.pt"
    if training["best_weights"] != str(weight) or sha256(weight) != training["best_sha256"]:
        raise ValueError("selected validation checkpoint changed")
    model = YOLO(str(weight))
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        records = [r for r in records if r["arena_label"] in HELDOUT]
        if len(records) != 32:
            raise ValueError("held-out denominator changed")
        for record in records:
            ball = next(a for a in record["annotations"] if a["type"] == "ball")
            camera = ball["image"] + 1
            stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
            calib = json.loads(archive.read(stem + ".json"))["calibration"]
            gt, _ = cv2.projectPoints(
                np.asarray(ball["center"], dtype=np.float64).reshape(1, 1, 3),
                np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
                np.asarray(calib["T"], dtype=np.float64),
                np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
                np.asarray(calib["kc"], dtype=np.float64))
            image = cv2.imdecode(np.frombuffer(archive.read(stem + "_0.png"), np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (calib["img_height"], calib["img_width"]):
                raise ValueError(f"image/calibration mismatch: {stem}")
            output = model.predict(image, imgsz=1280, conf=.05, classes=[0], device=0,
                                   verbose=False)[0]
            boxes = []
            for box in output.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                boxes.append({"confidence": float(box.conf[0]),
                              "center": [(x1+x2)/2, (y1+y2)/2],
                              "bbox": [x1, y1, x2, y2]})
            rows.append({"key": stem, "arena": record["arena_label"],
                         "visible": ball["visible"], "gt": gt.reshape(2).tolist(),
                         "boxes": sorted(boxes, key=lambda b: -b["confidence"])})
    result = {"protocol": {"split": "original-author CAEN/LIMOGES/ROANNE held-out arenas",
                            "training_checkpoint": "best.pt selected by three development validation arenas",
                            "image": "full annotated-camera *_0.png", "imgsz": 1280,
                            "confidence_floor": .05, "thresholds": THRESHOLDS,
                            "primary_threshold": .15, "pixel_tolerances": [10, 20],
                            "top1": "highest-confidence class-0 box", "no_test_tuning": True},
              "archive": str(ARCHIVE), "archive_sha256": ARCHIVE_SHA,
              "weights": str(weight), "weights_sha256": training["best_sha256"],
              "scores": {str(t): summary(rows, t) for t in THRESHOLDS}, "predictions": rows}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({t: result["scores"][t]["totals"] for t in result["scores"]}, indent=2))


if __name__ == "__main__":
    main()
