"""Frozen three-model comparison on verified Batch29 human ball centers."""

import json
import math
import statistics
from pathlib import Path

import cv2
from ultralytics import YOLO

from freeze_batch29_external_ball_inputs import GT, ROOT, sha256


HERE = Path(__file__).parent
INPUTS = HERE / "BATCH29_EXTERNAL_BALL_INPUT_MANIFEST_2026-09-21.json"
INPUTS_SHA = "0b9763a808057ceb5577d60d8aaa548f05d3c8863476df52be8941d2a88f266e"
OUTPUT = HERE / "BATCH29_EXTERNAL_BALL_DETECTOR_SCORE_2026-09-21.json"
THRESHOLDS = (.05, .15, .25)
MODELS = {
    "coco_yolo11n": (Path(__file__).resolve().parents[1] / "yolo11n.pt", 32, 1280,
                     "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    "ebard_yolov8n": (Path(r"local/data/public_models/e_bard_detection/BODD_yolov8n_0001.pt"), 0, 704,
                     "dfe3534d51bb21024d1a400c37f0c1fbf0c8b96ea9a56a5f3cb5454813bfd641"),
    "deepsport_arena_yolo11n": (Path(r"local/data/experiments/DEEPSPORT_ARENA_SUPERVISED_V1/training/yolo11n_1280_adamw_seed42/weights/best.pt"), 0, 1280,
                               "2da01f65377ca453560b35e09f4bbcb0122cec6085160744410c61febe10b64b"),
}


def score(rows, threshold):
    visible = [row for row in rows if row["ball_visible"] is True]
    invisible = [row for row in rows if row["ball_visible"] is False]
    ambiguous = [row for row in rows if row["ball_visible"] is None]
    candidates = [(row, next((box for box in row["boxes"] if box["confidence"] >= threshold), None))
                  for row in visible]
    result = {
        "visible": len(visible), "invisible": len(invisible), "ambiguous_unscored": len(ambiguous),
        "visible_with_candidate": sum(box is not None for _, box in candidates),
        "top1_within_1D": sum(box is not None and math.dist(row["gt_center_xy"], box["center"]) <= row["gt_apparent_diameter_px"]
                              for row, box in candidates),
        "top1_within_10px": sum(box is not None and math.dist(row["gt_center_xy"], box["center"]) <= 10
                                for row, box in candidates),
        "top1_within_20px": sum(box is not None and math.dist(row["gt_center_xy"], box["center"]) <= 20
                                for row, box in candidates),
        "any_candidate_within_1D": sum(any(box["confidence"] >= threshold and
                                            math.dist(row["gt_center_xy"], box["center"]) <= row["gt_apparent_diameter_px"]
                                            for box in row["boxes"]) for row in visible),
        "invisible_withheld": sum(not any(box["confidence"] >= threshold for box in row["boxes"])
                                  for row in invisible),
    }
    result["accuracy_visible_1D"] = result["top1_within_1D"] / len(visible) if visible else None
    return result


def summarize(rows, threshold):
    source_groups = sorted({row["source_group"] for row in rows})
    by_source = {source: score([row for row in rows if row["source_group"] == source], threshold)
                 for source in source_groups}
    by_split = {split: score([row for row in rows if row["split"] == split], threshold)
                for split in ("train", "development")}
    per_source = [value["accuracy_visible_1D"] for value in by_source.values()
                  if value["accuracy_visible_1D"] is not None]
    return {"overall": score(rows, threshold), "by_split": by_split, "by_source": by_source,
            "source_macro_1D": statistics.mean(per_source)}


def main():
    if sha256(INPUTS) != INPUTS_SHA:
        raise ValueError("input manifest changed")
    manifest = json.loads(INPUTS.read_text(encoding="utf-8"))
    if sha256(GT) != manifest["gt_sha256"] or manifest["counts"] != {
        "frames": 105, "events": 21, "source_groups": 15, "train_frames": 65,
        "development_frames": 40, "visible": 99, "invisible": 1, "ambiguous": 5}:
        raise ValueError("human label denominator changed")
    for item in manifest["images"]:
        image_path = ROOT / item["relative_path"]
        if image_path.stat().st_size != item["bytes"] or sha256(image_path) != item["sha256"]:
            raise ValueError(f"frame changed: {image_path}")
    labels = json.loads(GT.read_text(encoding="utf-8"))
    if [item["annotation_id"] for item in manifest["images"]] != [row["annotation_id"] for row in labels]:
        raise ValueError("label/image order changed")
    images = []
    for row in labels:
        image = cv2.imread(str(ROOT / row["image"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode: {row['image']}")
        if row["ball_visible"] is True:
            x, y = row["gt_center_xy"]
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0] and row["gt_apparent_diameter_px"] > 0):
                raise ValueError(f"invalid visible GT: {row['annotation_id']}")
        images.append(image)
    result = {"protocol": {"input_manifest_sha256": INPUTS_SHA, "thresholds": THRESHOLDS,
                           "primary_threshold": .15, "main_tolerance": "1 labeled apparent ball diameter",
                           "unscored_visibility": "None", "no_training_or_test_tuning": True},
              "models": {}, "runs": {}}
    for name, (weights, class_id, size, expected_sha) in MODELS.items():
        if sha256(weights) != expected_sha:
            raise ValueError(f"weight changed: {name}")
        model = YOLO(str(weights))
        if name == "ebard_yolov8n" and model.names[class_id] != "basketball":
            raise ValueError("E-BARD class mapping changed")
        rows = []
        for label, image in zip(labels, images):
            output = model.predict(image, imgsz=size, conf=.05, classes=[class_id],
                                   device=0, verbose=False)[0]
            boxes = []
            for box in output.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                boxes.append({"confidence": float(box.conf[0]),
                              "center": [(x1+x2)/2, (y1+y2)/2],
                              "bbox": [x1, y1, x2, y2]})
            rows.append({"annotation_id": label["annotation_id"], "clip_id": label["clip_id"],
                         "source_group": label["source_group"], "split": label["split"],
                         "relative_to_release_frames": label["relative_to_release_frames"],
                         "ball_visible": label["ball_visible"],
                         "gt_center_xy": label["gt_center_xy"],
                         "gt_apparent_diameter_px": label["gt_apparent_diameter_px"],
                         "boxes": sorted(boxes, key=lambda item: -item["confidence"])})
        result["models"][name] = {"weights": str(weights), "sha256": expected_sha,
                                  "class_id": class_id, "imgsz": size}
        result["runs"][name] = {"scores": {str(t): summarize(rows, t) for t in THRESHOLDS},
                                "predictions": rows}
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(name, json.dumps(result["runs"][name]["scores"]["0.15"]["overall"]), flush=True)


if __name__ == "__main__":
    main()
