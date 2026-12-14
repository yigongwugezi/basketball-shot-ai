"""Frozen full-frame basketball ball-detector baselines on DeepSport instants."""

import hashlib
import io
import json
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/deepsport-v8.zip")
OUTPUT = Path(__file__).parent / "DEEPSPORT_INITIAL_FROZEN_DETECTOR_SCORE_2026-09-21.json"
HELDOUT = {"KS-FR-CAEN", "KS-FR-LIMOGES", "KS-FR-ROANNE"}
MODELS = {
    "release_ball_v2": (ROOT / "models/release_ball_v2/best.pt", 0,
                        "b1469c67f3d54c13aa207eaae538e936e27102e8a9585883d59fda69e87a4158"),
    "coco_yolo11n": (ROOT / "yolo11n.pt", 32,
                     "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
}
IMAGE_SIZES = (640, 1280)
CONFIDENCE_FLOOR = 0.15
REPORT_THRESHOLDS = (0.15, 0.25)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def samples():
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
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
            rows.append({"key": stem, "arena": record["arena_label"], "game": record["game_id"],
                         "split": "test" if record["arena_label"] in HELDOUT else "development",
                         "visible": ball["visible"], "gt": point.reshape(2).tolist(), "image": image})
    return rows


def score(rows, predictions, threshold):
    grouped = defaultdict(list)
    for row, boxes in zip(rows, predictions):
        top = next((box for box in boxes if box["confidence"] >= threshold), None)
        detected = top is not None
        error = (float(np.linalg.norm(np.asarray(top["center"]) - np.asarray(row["gt"])))
                 if detected and row["visible"] else None)
        grouped[(row["split"], row["arena"])].append((row["visible"], detected, error))
    summary = {}
    for (split, arena), values in sorted(grouped.items()):
        visible = [value for value in values if value[0]]
        invisible = [value for value in values if not value[0]]
        errors = [value[2] for value in visible if value[2] is not None]
        summary[arena] = {"split": split, "visible": len(visible), "invisible": len(invisible),
                          "visible_with_any_candidate": sum(value[1] for value in visible),
                          "visible_top1_within_10px": sum(value[2] is not None and value[2] <= 10 for value in visible),
                          "visible_top1_within_20px": sum(value[2] is not None and value[2] <= 20 for value in visible),
                          "invisible_correctly_withheld": sum(not value[1] for value in invisible),
                          "median_detected_error_px": statistics.median(errors) if errors else None}
    totals = {}
    for split in ("development", "test"):
        subset = [value for value in summary.values() if value["split"] == split]
        totals[split] = {key: sum(value[key] for value in subset)
                         for key in ("visible", "invisible", "visible_with_any_candidate",
                                     "visible_top1_within_10px", "visible_top1_within_20px",
                                     "invisible_correctly_withheld")}
        totals[split]["arena_macro_10px_recall"] = (sum(value["visible_top1_within_10px"] / value["visible"]
                                                       for value in subset if value["visible"])
                                                  / sum(bool(value["visible"]) for value in subset))
    return {"totals": totals, "per_arena": summary}


def main():
    rows = samples()
    result = {"archive": str(ARCHIVE), "protocol": {
        "frame": "annotated camera's *_0.png, full image without GT crop",
        "top1": "highest confidence predicted class box above the stated floor",
        "confidence_floor": CONFIDENCE_FLOOR, "report_thresholds": REPORT_THRESHOLDS,
        "image_sizes": IMAGE_SIZES, "localization_tolerances_px": [10, 20],
        "source_split": "author's CAEN/LIMOGES/ROANNE test arenas; other arenas development"},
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
            run = {"scores": {str(threshold): score(rows, predictions, threshold)
                              for threshold in REPORT_THRESHOLDS},
                   "predictions": [{"key": row["key"], "split": row["split"], "arena": row["arena"],
                                    "visible": row["visible"], "gt": row["gt"], "boxes": boxes}
                                   for row, boxes in zip(rows, predictions)]}
            result["runs"][f"{name}_{size}"] = run
            OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print("finished", name, size, run["scores"]["0.15"]["totals"], flush=True)


if __name__ == "__main__":
    main()
