"""Development-arena-only tiled ball proposal probe; held-out images are never opened."""

import hashlib
import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/deepsport-v8.zip")
OUTPUT = Path(__file__).with_name("DEEPSPORT_DEV_TILED_BALL_PROBE_2026-09-21.json")
HELDOUT = {"KS-FR-CAEN", "KS-FR-LIMOGES", "KS-FR-ROANNE"}
MODELS = {
    "release_ball_v2": (ROOT / "models/release_ball_v2/best.pt", 0,
                        "b1469c67f3d54c13aa207eaae538e936e27102e8a9585883d59fda69e87a4158"),
    "coco_yolo11n": (ROOT / "yolo11n.pt", 32,
                     "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
}
THRESHOLDS = (0.05, 0.15, 0.25)


def grid(image, overlapping):
    height, width = image.shape[:2]
    if overlapping:
        crop_width, crop_height = round(width * .45), round(height * .67)
        xs = (0, (width - crop_width) // 2, width - crop_width)
        ys = (0, height - crop_height)
        windows = [(x, y, x + crop_width, y + crop_height) for y in ys for x in xs]
    else:
        windows = [(width * col // 3, height * row // 2,
                    width * (col + 1) // 3, height * (row + 1) // 2)
                   for row in range(2) for col in range(3)]
    return [(image[y1:y2, x1:x2], x1, y1) for x1, y1, x2, y2 in windows]


def summaries(rows):
    scores = {}
    for threshold in THRESHOLDS:
        visible = [r for r in rows if r["visible"]]
        invisible = [r for r in rows if not r["visible"]]
        top = [(r, next((b for b in r["boxes"] if b["confidence"] >= threshold), None))
               for r in visible]
        oracle = [(r, [b for b in r["boxes"] if b["confidence"] >= threshold])
                  for r in visible]
        scores[str(threshold)] = {
            "visible": len(visible), "invisible": len(invisible),
            "visible_with_candidate": sum(b is not None for _, b in top),
            "top1_within_10px": sum(b is not None and math.dist(r["gt"], b["center"]) <= 10
                                      for r, b in top),
            "top1_within_20px": sum(b is not None and math.dist(r["gt"], b["center"]) <= 20
                                      for r, b in top),
            "any_candidate_within_10px": sum(any(math.dist(r["gt"], b["center"]) <= 10 for b in boxes)
                                             for r, boxes in oracle),
            "any_candidate_within_20px": sum(any(math.dist(r["gt"], b["center"]) <= 20 for b in boxes)
                                             for r, boxes in oracle),
            "invisible_withheld": sum(all(b["confidence"] < threshold for b in r["boxes"])
                                      for r in invisible),
            "total_candidate_boxes": sum(sum(b["confidence"] >= threshold for b in r["boxes"])
                                         for r in rows),
        }
    return scores


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        records = [r for r in records if r["arena_label"] not in HELDOUT]
        assert len(records) == 123
        result = {"protocol": {
            "split": "only initial-v8 development arenas; held-out image bytes never opened",
            "methods": ["3x2_nonoverlap", "3x2_overlap"], "tile_imgsz": 640,
            "confidence_floor": 0.05, "thresholds": THRESHOLDS,
            "tile_positions": "image-fraction deterministic, GT-independent",
            "top1": "highest confidence over all six tiles; no cross-tile NMS",
            "oracle_any_candidate": "posthoc proposal ceiling, not a deployable selector"},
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
                for index, record in enumerate(records, 1):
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
                    if index % 25 == 0:
                        print(model_name, method, index, "/", len(records), flush=True)
                result["runs"][f"{model_name}_{method}"] = {
                    "scores": summaries(predictions), "predictions": predictions}
                OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print("finished", model_name, method, summaries(predictions), flush=True)


if __name__ == "__main__":
    main()
