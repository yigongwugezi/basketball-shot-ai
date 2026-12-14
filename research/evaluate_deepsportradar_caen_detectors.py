"""Frozen supplementary new-game ball-detector score on DeepSportRadar CAEN/24547."""

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_deepsport_initial_detectors import (CONFIDENCE_FLOOR, IMAGE_SIZES,
                                                   MODELS, REPORT_THRESHOLDS, sha256)


HERE = Path(__file__).parent
METADATA = Path(r"local/data/public_data/downloads/deepsport/basketball-instants-dataset-v4-metadata.bin")
ROOT = Path(r"local/data/public_data/downloads/deepsport/deepsportradar-v4-caen24547")
OUTPUT = HERE / "DEEPSPORTRADAR_CAEN24547_FROZEN_DETECTOR_SCORE_2026-09-21.json"


def samples():
    with zipfile.ZipFile(METADATA) as archive:
        records = json.loads(archive.read("basketball-instants-dataset.json"))
    rows = []
    for record in records:
        if (record["arena_label"], record["game_id"]) != ("KS-FR-CAEN", 24547):
            continue
        ball = next(annotation for annotation in record["annotations"] if annotation["type"] == "ball")
        stem = f"KS-FR-CAEN/24547/camcourt{ball['image'] + 1}_{record['timestamp']}"
        view = json.loads((ROOT / (stem + ".json")).read_text())
        calib = view["calibration"]
        point, _ = cv2.projectPoints(
            np.asarray(ball["center"], dtype=np.float64).reshape(1, 1, 3),
            np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
            np.asarray(calib["T"], dtype=np.float64),
            np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
            np.asarray(calib["kc"], dtype=np.float64),
        )
        image = cv2.imread(str(ROOT / (stem + "_0.png")), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (calib["img_height"], calib["img_width"]):
            raise ValueError(f"image/calibration mismatch: {stem}")
        rows.append({"key": stem, "visible": ball["visible"], "gt": point.reshape(2).tolist(),
                     "image": image})
    if len(rows) != 10 or sum(row["visible"] for row in rows) != 9:
        raise ValueError("unexpected supplementary test denominator")
    return rows


def score(rows, predictions, threshold):
    result = {"visible": 0, "invisible": 0, "visible_with_any_candidate": 0,
              "visible_top1_within_10px": 0, "visible_top1_within_20px": 0,
              "invisible_correctly_withheld": 0}
    for row, boxes in zip(rows, predictions):
        top = next((box for box in boxes if box["confidence"] >= threshold), None)
        if row["visible"]:
            result["visible"] += 1
            if top is not None:
                result["visible_with_any_candidate"] += 1
                error = float(np.linalg.norm(np.asarray(top["center"]) - np.asarray(row["gt"])))
                result["visible_top1_within_10px"] += error <= 10
                result["visible_top1_within_20px"] += error <= 20
        else:
            result["invisible"] += 1
            result["invisible_correctly_withheld"] += top is None
    return result


def main():
    rows = samples()
    report = {"source": "DeepSportRadar Kaggle v4 / KS-FR-CAEN/24547",
              "protocol": {"test": "10 new instants absent from initial DeepSport v8; annotated camera *_0.png",
                           "input": "full image; no GT crop", "image_sizes": IMAGE_SIZES,
                           "confidence_floor": CONFIDENCE_FLOOR, "report_thresholds": REPORT_THRESHOLDS,
                           "localization_tolerances_px": [10, 20],
                           "top1": "highest confidence predicted class box"},
              "models": {}, "runs": {}}
    for name, (weights, class_id, expected_hash) in MODELS.items():
        digest = sha256(weights)
        if digest != expected_hash:
            raise ValueError(f"model hash changed: {name}")
        report["models"][name] = {"weights": str(weights), "sha256": digest, "class_id": class_id}
        model = YOLO(str(weights))
        for size in IMAGE_SIZES:
            predictions = []
            for start in range(0, len(rows), 4):
                outputs = model.predict([row["image"] for row in rows[start:start + 4]],
                                        imgsz=size, conf=CONFIDENCE_FLOOR,
                                        classes=[class_id], device=0, verbose=False)
                for output in outputs:
                    boxes = []
                    for box in output.boxes:
                        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                        boxes.append({"confidence": float(box.conf[0]),
                                      "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                                      "bbox": [x1, y1, x2, y2]})
                    predictions.append(sorted(boxes, key=lambda item: -item["confidence"]))
            report["runs"][f"{name}_{size}"] = {
                "scores": {str(threshold): score(rows, predictions, threshold)
                           for threshold in REPORT_THRESHOLDS},
                "predictions": [{"key": row["key"], "visible": row["visible"],
                                 "gt": row["gt"], "boxes": boxes}
                                for row, boxes in zip(rows, predictions)]}
            OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print("finished", name, size, report["runs"][f"{name}_{size}"]["scores"]["0.15"], flush=True)


if __name__ == "__main__":
    main()
