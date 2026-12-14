"""Frozen image-only basketball detector score on DeepSport ballistic instants."""

import json
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_deepsport_initial_detectors import (CONFIDENCE_FLOOR, IMAGE_SIZES,
                                                   MODELS, REPORT_THRESHOLDS, sha256)


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/ballistic-raw-sequences-v4.zip")
OUTPUT = Path(__file__).parent / "DEEPSPORT_BALLISTIC_FROZEN_DETECTOR_SCORE_2026-09-21.json"


def samples():
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("raw-basketball-sequences-dataset.json"))
        for record in records:
            ball = next(annotation for annotation in record["annotations"] if annotation["type"] == "ball")
            camera = ball["image"] + 1
            stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
            view = json.loads(archive.read(stem + ".json"))
            calib = view["calibration"]
            point, _ = cv2.projectPoints(
                np.asarray(ball["center"], dtype=np.float64).reshape(1, 1, 3),
                np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
                np.asarray(calib["T"], dtype=np.float64),
                np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
                np.asarray(calib["kc"], dtype=np.float64),
            )
            image = cv2.imdecode(np.frombuffer(archive.read(stem + "_0.png"), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (calib["img_height"], calib["img_width"]):
                raise ValueError(f"unreadable image or calibration mismatch: {stem}")
            rows.append({"key": stem, "source": f"{record['arena_label']}/{record['game_id']}",
                         "visible": ball["visible"], "gt": point.reshape(2).tolist(), "image": image})
    return rows


def score(rows, predictions, threshold):
    grouped = defaultdict(list)
    for row, boxes in zip(rows, predictions):
        top = next((box for box in boxes if box["confidence"] >= threshold), None)
        error = (float(np.linalg.norm(np.asarray(top["center"]) - np.asarray(row["gt"])))
                 if top is not None and row["visible"] is True else None)
        grouped[row["source"]].append((row["visible"], top is not None, error))
    per_source = {}
    for source, values in sorted(grouped.items()):
        visible = [v for v in values if v[0] is True]
        invisible = [v for v in values if v[0] is False]
        unknown = [v for v in values if v[0] is None]
        errors = [v[2] for v in visible if v[2] is not None]
        per_source[source] = {
            "visible": len(visible), "explicit_invisible": len(invisible),
            "unknown_visibility": len(unknown),
            "visible_with_any_candidate": sum(v[1] for v in visible),
            "visible_top1_within_10px": sum(v[2] is not None and v[2] <= 10 for v in visible),
            "visible_top1_within_20px": sum(v[2] is not None and v[2] <= 20 for v in visible),
            "explicit_invisible_correctly_withheld": sum(not v[1] for v in invisible),
            "unknown_visibility_with_candidate_unscored": sum(v[1] for v in unknown),
            "median_detected_error_px": statistics.median(errors) if errors else None,
        }
    count_keys = ("visible", "explicit_invisible", "unknown_visibility", "visible_with_any_candidate",
                  "visible_top1_within_10px", "visible_top1_within_20px",
                  "explicit_invisible_correctly_withheld", "unknown_visibility_with_candidate_unscored")
    totals = {key: sum(value[key] for value in per_source.values()) for key in count_keys}
    totals["source_macro_10px_recall"] = statistics.mean(
        value["visible_top1_within_10px"] / value["visible"] for value in per_source.values())
    return {"totals": totals, "per_source": per_source}


def main():
    rows = samples()
    result = {"archive": str(ARCHIVE), "protocol": {
        "frame": "annotated camera's *_0.png, full image without GT crop",
        "visibility": "true positive denominator; false explicit negative; null unscored unknown",
        "top1": "highest confidence predicted class box above the stated floor",
        "confidence_floor": CONFIDENCE_FLOOR, "report_thresholds": REPORT_THRESHOLDS,
        "image_sizes": IMAGE_SIZES, "localization_tolerances_px": [10, 20],
        "source_split": "Gravelines 2018 game 25050 and Strasbourg 2018 game 33361, reported separately"},
        "models": {}, "runs": {}}
    for name, (weights, class_id, expected_hash) in MODELS.items():
        actual_hash = sha256(weights)
        if actual_hash != expected_hash:
            raise ValueError(f"model hash changed: {name}")
        result["models"][name] = {"weights": str(weights), "sha256": actual_hash, "class_id": class_id}
        model = YOLO(str(weights))
        for size in IMAGE_SIZES:
            predictions = []
            for start in range(0, len(rows), 4):
                batch = rows[start:start + 4]
                outputs = model.predict([row["image"] for row in batch], imgsz=size,
                                        conf=CONFIDENCE_FLOOR, classes=[class_id], device=0,
                                        verbose=False)
                for output in outputs:
                    boxes = []
                    for box in output.boxes:
                        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                        boxes.append({"confidence": float(box.conf[0]),
                                      "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                                      "bbox": [x1, y1, x2, y2]})
                    predictions.append(sorted(boxes, key=lambda item: -item["confidence"]))
                if (start + len(batch)) % 40 < 4:
                    print(name, size, "processed", start + len(batch), "/", len(rows), flush=True)
            result["runs"][f"{name}_{size}"] = {
                "scores": {str(threshold): score(rows, predictions, threshold)
                           for threshold in REPORT_THRESHOLDS},
                "predictions": [{"key": row["key"], "source": row["source"],
                                 "visible": row["visible"], "gt": row["gt"], "boxes": boxes}
                                for row, boxes in zip(rows, predictions)],
            }
            OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print("finished", name, size, result["runs"][f"{name}_{size}"]["scores"]["0.15"]["totals"], flush=True)


if __name__ == "__main__":
    main()
