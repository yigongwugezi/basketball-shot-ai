"""Fixed 3x2 E-BARD scale ablation on already-observed Batch29 frames."""

import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from evaluate_batch29_external_ball_detectors import INPUTS, INPUTS_SHA, MODELS, THRESHOLDS, summarize
from freeze_batch29_external_ball_inputs import GT, ROOT, sha256
from probe_deepsport_dev_tiled_ball import grid


OUTPUT = Path(__file__).with_name("BATCH29_EBARD_TILED_SCORE_2026-09-21.json")


def main():
    if sha256(INPUTS) != INPUTS_SHA:
        raise ValueError("input manifest changed")
    manifest = json.loads(INPUTS.read_text(encoding="utf-8"))
    if sha256(GT) != manifest["gt_sha256"] or manifest["counts"] != {
        "frames": 105, "events": 21, "source_groups": 15, "train_frames": 65,
        "development_frames": 40, "visible": 99, "invisible": 1, "ambiguous": 5,
    }:
        raise ValueError("human label denominator changed")
    labels = json.loads(GT.read_text(encoding="utf-8"))
    if [item["annotation_id"] for item in manifest["images"]] != [row["annotation_id"] for row in labels]:
        raise ValueError("label/image order changed")
    for item in manifest["images"]:
        path = ROOT / item["relative_path"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"frame changed: {path}")
    weights, class_id, size, expected_sha = MODELS["ebard_yolov8n"]
    if sha256(weights) != expected_sha:
        raise ValueError("weight changed")
    model = YOLO(str(weights))
    if model.names[class_id] != "basketball":
        raise ValueError("E-BARD class mapping changed")
    rows = []
    for i, label in enumerate(labels, 1):
        image = cv2.imread(str(ROOT / label["image"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode: {label['image']}")
        if label["ball_visible"] is True:
            x, y = label["gt_center_xy"]
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0] and label["gt_apparent_diameter_px"] > 0):
                raise ValueError(f"invalid visible GT: {label['annotation_id']}")
        tiles = grid(image, overlapping=False)
        outputs = model.predict([tile for tile, _, _ in tiles], imgsz=size, conf=.05,
                                classes=[class_id], device=0, verbose=False)
        boxes = []
        for output, (_, dx, dy) in zip(outputs, tiles):
            for box in output.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
                boxes.append({"confidence": float(box.conf[0]), "center": [(x1+x2)/2, (y1+y2)/2],
                              "bbox": [x1, y1, x2, y2]})
        rows.append({key: label[key] for key in ("annotation_id", "clip_id", "source_group", "split",
                                                  "relative_to_release_frames", "ball_visible",
                                                  "gt_center_xy", "gt_apparent_diameter_px")}
                    | {"boxes": sorted(boxes, key=lambda item: -item["confidence"])})
        if i % 15 == 0:
            print(f"{i}/{len(labels)}", flush=True)
    result = {"protocol": {"input_manifest_sha256": INPUTS_SHA, "weight_sha256": expected_sha,
                           "model": "E-BARD YOLOv8n basketball class 0", "tile_grid": "3x2 nonoverlapping",
                           "imgsz_per_tile": size, "thresholds": THRESHOLDS, "primary_threshold": .15,
                           "main_tolerance": "1 labeled apparent ball diameter", "exploratory": True},
              "scores": {str(t): summarize(rows, t) for t in THRESHOLDS}, "predictions": rows}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["scores"]["0.15"]["overall"]), flush=True)


if __name__ == "__main__":
    main()
