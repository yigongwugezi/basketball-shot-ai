"""Predeclared held-out tiled inference, identical to the development probe."""

import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from probe_deepsport_dev_tiled_ball import ARCHIVE, HELDOUT, MODELS, grid, summaries


OUTPUT = Path(__file__).with_name("DEEPSPORT_TILED_HOLDOUT_FROZEN_SCORE_2026-09-21.json")


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        records = [r for r in records if r["arena_label"] in HELDOUT]
        assert len(records) == 32
        result = {"protocol": {
            "split": "author's CAEN/LIMOGES/ROANNE held-out arenas",
            "methods": ["3x2_nonoverlap", "3x2_overlap"], "tile_imgsz": 640,
            "confidence_floor": 0.05, "thresholds": [0.05, 0.15, 0.25],
            "primary_threshold": 0.15, "primary_localization_tolerance_px": 10,
            "top1": "highest confidence over all six tiles; no cross-tile NMS",
            "oracle_any_candidate": "posthoc proposal ceiling, not a deployable selector",
            "selection": "all two models x two layouts, predeclared before development scores"},
                  "archive": str(ARCHIVE), "models": {}, "runs": {}}
        for model_name, (weights, class_id, expected_sha) in MODELS.items():
            actual_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(f"weight hash mismatch: {model_name}")
            result["models"][model_name] = {"weights": str(weights), "sha256": actual_sha,
                                              "class_id": class_id}
            model = YOLO(str(weights))
            for method, overlapping in (("3x2_nonoverlap", False), ("3x2_overlap", True)):
                predictions = []
                for record in records:
                    ball = next(a for a in record["annotations"] if a["type"] == "ball")
                    camera = ball["image"] + 1
                    stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
                    calib = json.loads(archive.read(stem + ".json"))["calibration"]
                    point, _ = cv2.projectPoints(
                        np.asarray(ball["center"], dtype=np.float64).reshape(1, 1, 3),
                        np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
                        np.asarray(calib["T"], dtype=np.float64),
                        np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
                        np.asarray(calib["kc"], dtype=np.float64))
                    image = cv2.imdecode(np.frombuffer(archive.read(stem + "_0.png"), np.uint8),
                                         cv2.IMREAD_COLOR)
                    if image is None or image.shape[:2] != (calib["img_height"], calib["img_width"]):
                        raise ValueError(f"image/calibration mismatch: {stem}")
                    crops = grid(image, overlapping)
                    outputs = model.predict([crop for crop, _, _ in crops], imgsz=640,
                                            conf=0.05, classes=[class_id], device=0, verbose=False)
                    boxes = []
                    for output, (_, ox, oy) in zip(outputs, crops):
                        for box in output.boxes:
                            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                            boxes.append({"confidence": float(box.conf[0]),
                                          "center": [(x1 + x2) / 2 + ox, (y1 + y2) / 2 + oy],
                                          "bbox": [x1 + ox, y1 + oy, x2 + ox, y2 + oy]})
                    predictions.append({"key": stem, "arena": record["arena_label"],
                                        "visible": ball["visible"], "gt": point.reshape(2).tolist(),
                                        "boxes": sorted(boxes, key=lambda b: -b["confidence"])})
                result["runs"][f"{model_name}_{method}"] = {
                    "scores": summaries(predictions), "predictions": predictions}
                OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print("finished", model_name, method, summaries(predictions), flush=True)


if __name__ == "__main__":
    main()
