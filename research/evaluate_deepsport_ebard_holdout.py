"""Frozen DeepSport arena holdout for E-BARD's published YOLOv8n weights."""

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_deepsport_arena_trained_holdout import ARCHIVE, ARCHIVE_SHA, HELDOUT, sha256, summary


WEIGHTS = Path(r"local/data/public_models/e_bard_detection/BODD_yolov8n_0001.pt")
WEIGHTS_SHA = "dfe3534d51bb21024d1a400c37f0c1fbf0c8b96ea9a56a5f3cb5454813bfd641"
MODEL_REVISION = "3f4789c4431aa73269f60107a4ba0a5f86b7af8b"
OUTPUT = Path(__file__).with_name("DEEPSPORT_EBARD_FROZEN_SCORE_2026-09-21.json")
THRESHOLDS = (.05, .15, .25)


def main():
    if sha256(ARCHIVE) != ARCHIVE_SHA or sha256(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("source archive or model hash changed")
    model = YOLO(str(WEIGHTS))
    if model.names[0] != "basketball":
        raise ValueError("class zero is not basketball")
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        records = [r for r in records if r["arena_label"] in HELDOUT]
        if len(records) != 32:
            raise ValueError("heldout denominator changed")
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
            prediction = model.predict(image, imgsz=704, conf=.05, classes=[0],
                                       device="cpu", verbose=False)[0]
            boxes = []
            for box in prediction.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                boxes.append({"confidence": float(box.conf[0]),
                              "center": [(x1+x2)/2, (y1+y2)/2],
                              "bbox": [x1, y1, x2, y2]})
            rows.append({"key": stem, "arena": record["arena_label"],
                         "visible": ball["visible"], "gt": gt.reshape(2).tolist(),
                         "boxes": sorted(boxes, key=lambda b: -b["confidence"])})
    result = {"protocol": {"model_source": "E-BARD 2024-25 NBA",
                           "model_revision": MODEL_REVISION, "image": "full annotated-camera *_0.png",
                           "imgsz": 704, "class_id": 0, "thresholds": THRESHOLDS,
                           "primary_threshold": .25, "pixel_tolerances": [10, 20],
                           "inference_device": "cpu", "no_test_tuning": True},
              "archive_sha256": ARCHIVE_SHA, "weights_sha256": WEIGHTS_SHA,
              "scores": {str(t): summary(rows, t) for t in THRESHOLDS}, "predictions": rows}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({t: result["scores"][t]["totals"] for t in result["scores"]}, indent=2))


if __name__ == "__main__":
    main()
