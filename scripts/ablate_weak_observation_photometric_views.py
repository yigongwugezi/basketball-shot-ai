#!/usr/bin/env python3
"""Burned diagnostic: do fixed photometric views expose weak true-ball evidence?"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch  # Must precede packages that may load sklearn DLLs on this host.
import cv2
import numpy as np
from ultralytics import YOLO


VIEWS = ("raw", "gamma_05", "clahe", "retinex", "negative")
FLOOR = 0.01
QUALIFICATION_REFERENCE = 0.15
ASSOCIATION_DIAMETERS = 1.5  # Frozen candidate-association window reused from V4.


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def transform(image: np.ndarray, name: str) -> np.ndarray:
    if name == "raw":
        return image
    if name == "negative":
        return 255 - image
    if name == "gamma_05":
        lut = np.rint(255 * np.sqrt(np.arange(256, dtype=np.float32) / 255)).astype(np.uint8)
        return cv2.LUT(image, lut)
    if name == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if name == "retinex":
        value = image.astype(np.float32) + 1.0
        log_reflectance = np.log(value) - np.log(cv2.GaussianBlur(value, (0, 0), 30))
        channels = [cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX) for channel in cv2.split(log_reflectance)]
        return cv2.merge(channels).astype(np.uint8)
    raise ValueError(name)


def infer(model: YOLO, image: np.ndarray, center: list[float], diameter: float,
          prior_center: list[float]) -> dict:
    result = model.predict(image, imgsz=640, conf=0.001, classes=[0], max_det=100,
                           device="cpu", verbose=False)[0]
    detections, matches = [], []
    if result.boxes is not None:
        for box in result.boxes:
            xyxy = [float(v) for v in box.xyxy[0]]
            candidate = [(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2]
            distance = math.dist(candidate, center)
            confidence = float(box.conf[0])
            in_gate = math.dist(candidate, prior_center) <= ASSOCIATION_DIAMETERS * diameter
            detections.append((confidence, distance <= diameter, in_gate))
            if distance <= diameter and in_gate:
                matches.append((confidence, distance, candidate, xyxy))
    global_distractors = [confidence for confidence, is_match, _ in detections if not is_match]
    gated_distractors = [confidence for confidence, is_match, in_gate in detections if in_gate and not is_match]
    common = {"global_detections_at_0.01": sum(confidence >= FLOOR for confidence, _, _ in detections),
              "global_identity_distractors_at_0.01": sum(confidence >= FLOOR for confidence in global_distractors),
              "identity_distractors_at_0.01": sum(confidence >= FLOOR for confidence in gated_distractors),
              "max_identity_distractor_confidence": round(max(gated_distractors, default=0.0), 6)}
    if not matches:
        return {"gt_match": False, "confidence": 0.0, "distance_px": None,
                "center_xy": None, "bbox_xyxy": None, **common}
    confidence, distance, candidate, xyxy = max(matches)
    return {"gt_match": True, "confidence": round(confidence, 6),
            "distance_px": round(distance, 3),
            "center_xy": [round(v, 3) for v in candidate],
            "bbox_xyxy": [round(v, 3) for v in xyxy], **common}


def render_contact_sheet(pack: Path, output: Path, rows: list[dict]) -> None:
    for row in rows:
        image = cv2.imread(str(pack / row["image"]))
        tiles = []
        for name in VIEWS:
            tile = transform(image, name).copy()
            gt = tuple(round(v) for v in row["gt_center_xy"])
            cv2.circle(tile, gt, max(5, round(row["gt_apparent_diameter_px"] / 2)), (0, 255, 0), 2)
            hit = row["views"][name]
            if hit["center_xy"]:
                cv2.circle(tile, tuple(round(v) for v in hit["center_xy"]), 7, (255, 0, 255), 2)
            label = f"{name} conf={hit['confidence']:.3f}"
            cv2.rectangle(tile, (0, 0), (310, 28), (0, 0, 0), -1)
            cv2.putText(tile, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            height = 270
            tiles.append(cv2.resize(tile, (round(tile.shape[1] * height / tile.shape[0]), height)))
        cv2.imwrite(str(output / f"{row['annotation_id']}.jpg"), cv2.hconcat(tiles),
                    [cv2.IMWRITE_JPEG_QUALITY, 94])


def main(pack: Path, weights: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    gt = load(pack / "VERIFIED_GT.json")
    priors = {row["annotation_id"]: [row["selected_observation"]["center_x_px"],
                                      row["selected_observation"]["center_y_px"]]
              for row in load(pack / "SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json")}
    visible = [row for row in gt if row["ball_visible"] is True]
    model = YOLO(str(weights))
    records = []
    for index, row in enumerate(visible, 1):
        image = cv2.imread(str(pack / row["image"]))
        if image is None:
            raise FileNotFoundError(pack / row["image"])
        views = {name: infer(model, transform(image, name), row["gt_center_xy"],
                             float(row["gt_apparent_diameter_px"]), priors[row["annotation_id"]]) for name in VIEWS}
        best_name = max(VIEWS, key=lambda name: views[name]["confidence"])
        records.append({**{key: row.get(key) for key in (
            "annotation_id", "case", "source_group", "frame_index", "image", "gt_center_xy",
            "gt_apparent_diameter_px", "occluded", "near_hand", "free_flight", "near_rim")},
            "views": views, "best_view": best_name,
            "temporal_prior_xy": priors[row["annotation_id"]],
            "best_confidence": views[best_name]["confidence"],
            "gain_over_raw": round(views[best_name]["confidence"] - views["raw"]["confidence"], 6)})
        print(f"[{index:02d}/{len(visible)}] {row['annotation_id']} best={best_name} {views[best_name]['confidence']:.3f}", flush=True)

    def view_summary(name: str) -> dict:
        confidences = [row["views"][name]["confidence"] for row in records]
        return {"gt_candidate_at_0.01": sum(value >= FLOOR for value in confidences),
                "gt_candidate_at_0.15": sum(value >= QUALIFICATION_REFERENCE for value in confidences),
                "median_gt_confidence": round(statistics.median(confidences), 6),
                "improved_over_raw": sum(value > row["views"]["raw"]["confidence"] for value, row in zip(confidences, records)),
                "lost_vs_raw_at_0.01": sum(value < FLOOR <= row["views"]["raw"]["confidence"] for value, row in zip(confidences, records)),
                "global_identity_distractors_at_0.01": sum(row["views"][name]["global_identity_distractors_at_0.01"] for row in records),
                "identity_distractors_at_0.01": sum(row["views"][name]["identity_distractors_at_0.01"] for row in records),
                "frames_with_distractor_at_0.15": sum(row["views"][name]["max_identity_distractor_confidence"] >= QUALIFICATION_REFERENCE for row in records)}

    summary = {name: view_summary(name) for name in VIEWS}
    summary["multi_view_oracle"] = {
        "gt_candidate_at_0.01": sum(row["best_confidence"] >= FLOOR for row in records),
        "gt_candidate_at_0.15": sum(row["best_confidence"] >= QUALIFICATION_REFERENCE for row in records),
        "wins": {name: sum(row["best_view"] == name for row in records) for name in VIEWS},
    }
    payload = {"schema_version": "P_EYE_PHOTOMETRIC_VIEW_ABLATION_V1",
               "scope": "burned weak-observation diagnostic; no production or fresh-exam claim",
               "detector": str(weights), "device": "cpu", "visible_gt_frames": len(records),
               "fixed_views": list(VIEWS),
               "match_rule": "detector center within one human-GT ball diameter and frozen 1.5-diameter temporal association gate",
               "thresholds_predeclared": [FLOOR, QUALIFICATION_REFERENCE], "summary": summary, "frames": records}
    save(output / "RESULTS.json", payload)
    interesting = sorted(records, key=lambda row: row["gain_over_raw"], reverse=True)[:6]
    render_contact_sheet(pack, output, interesting)
    lines = ["# Photometric view ablation V1", "", payload["scope"], "",
             f"Visible GT frames: {len(records)}", "", "| View | Recall @.01 | Recall @.15 | Median GT conf | Improved | Lost @.01 | Gated distractors @.01 | Global distractors @.01 | Gated false frames @.15 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in VIEWS:
        item = summary[name]
        lines.append(f"| {name} | {item['gt_candidate_at_0.01']}/{len(records)} | {item['gt_candidate_at_0.15']}/{len(records)} | {item['median_gt_confidence']:.4f} | {item['improved_over_raw']} | {item['lost_vs_raw_at_0.01']} | {item['identity_distractors_at_0.01']} | {item['global_identity_distractors_at_0.01']} | {item['frames_with_distractor_at_0.15']} |")
    oracle = summary["multi_view_oracle"]
    lines += ["", f"Multi-view oracle recall: {oracle['gt_candidate_at_0.01']}/{len(records)} @.01; {oracle['gt_candidate_at_0.15']}/{len(records)} @.15.",
              f"Winning views: {oracle['wins']}", "",
              "Oracle means only that at least one fixed view exposes a GT-near proposal; it is not a deployable selector."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def self_test() -> None:
    image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    assert all(transform(image, name).shape == image.shape for name in VIEWS)
    assert np.array_equal(transform(image, "raw"), image)
    assert np.array_equal(transform(image, "negative"), 255 - image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not all((args.pack, args.weights, args.output)):
            parser.error("--pack, --weights and --output are required")
        main(args.pack, args.weights, args.output)
