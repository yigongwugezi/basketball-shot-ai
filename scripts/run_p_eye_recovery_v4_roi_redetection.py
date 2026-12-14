#!/usr/bin/env python3
"""Burned-gap test: use TAPNext only to aim local detector crops."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import full_pool

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
V2 = DATA / "P_EYE_RECOVERY_V2"
V3 = DATA / "P_EYE_RECOVERY_V3"
OUT = DATA / "P_EYE_RECOVERY_V4"
RF_HOME = Path(r"local/data/model_zoo/P-EYE-01/RF-DETR")
CANDIDATE_FLOOR = 0.01
ROI_DIAMETERS = (8, 16)
STRICT_MATCH_DIAMETERS = 0.5  # Detection center must land inside the estimated ball disk.
ASSOCIATION_DIAMETERS = 1.5  # Report the wider B2/V3 association neighborhood separately.

SPECS = {
    "current_general_ball": {
        "kind": "yolo", "weights": ROOT / "yolo11n.pt", "classes": [0, 32], "target": 32,
    },
    "release_ball_v2": {
        "kind": "yolo", "weights": ROOT / "models" / "release_ball_v2" / "best.pt", "classes": [0], "target": 0,
    },
    "rf_detr_medium": {
        "kind": "rfdetr", "weights": RF_HOME / "rf-detr-medium.pth", "variant": "medium", "target": 37,
    },
    "rf_detr_large": {
        "kind": "rfdetr", "weights": RF_HOME / "rf-detr-large-2026.pth", "variant": "large", "target": 37,
    },
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected_diameter(case: int, frame: int, labels: list[dict]) -> float:
    x1 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X1.json")
    pools = full_pool(x1)
    sizes = {
        row["frame"]: candidate.short_side
        for row in labels if row.get("matched_candidate_id")
        for candidate in pools.get(row["frame"], [])
        if candidate.observation_id == row["matched_candidate_id"]
    }
    before = max((value for value in sizes if value < frame), default=None)
    after = min((value for value in sizes if value > frame), default=None)
    if before is not None and after is not None:
        weight = (frame - before) / (after - before)
        return sizes[before] * (1 - weight) + sizes[after] * weight
    return sizes[before if before is not None else after]


def gap_rows() -> list[dict]:
    gt = load(V2 / "POST_RELEASE_BALL_GT_V1.json")
    ablation = {row["case"]: row for row in load(V3 / "GAP_AWARE_TAPNEXT_ABLATION_V2.json")["cases"]}
    rows = []
    for case_data in gt["cases"]:
        case = case_data["case"]
        anchor = ablation[case].get("anchor")
        if not anchor:
            continue
        trace_path = next((V3 / "tapnext_gap_aware_traces").glob(f"CASE_{case:02d}_f{anchor['frame']}_to_*.json"))
        trace = load(trace_path)
        x1 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X1.json")
        pools = full_pool(x1)
        anchor_candidate = next(
            candidate for candidate in pools[anchor["frame"]]
            if candidate.observation_id == anchor["candidate_id"]
        )
        for label in case_data["frames"]:
            if label["candidate_status"] != "VISIBLE_NO_CANDIDATE":
                continue
            tap = trace[str(label["frame"])]
            rows.append({
                "case": case,
                "source": case_data["source"],
                "frame": label["frame"],
                "gt_xy": label["center_xy"],
                "tap_xy": tap["xy"],
                "tap_visible": tap["visible"],
                "anchor_frame": anchor["frame"],
                "anchor_candidate_id": anchor["candidate_id"],
                "anchor_diameter_px": float(anchor_candidate.short_side),
                "expected_diameter_px": expected_diameter(case, label["frame"], case_data["frames"]),
                "frame_path": str(FIRST / f"CASE_{case:02d}" / "frames" / f"frame_{label['frame']:06d}.jpg"),
            })
    assert len(rows) == 11 and all(row["tap_visible"] for row in rows)
    return rows


def crop_box(row: dict, image: Image.Image, multiplier: int) -> tuple[int, int, int, int]:
    side = min(image.width, image.height, max(64, round(multiplier * row["anchor_diameter_px"])))
    cx, cy = row["tap_xy"]
    x0 = max(0, min(image.width - side, round(cx - side / 2)))
    y0 = max(0, min(image.height - side, round(cy - side / 2)))
    return x0, y0, x0 + side, y0 + side


def make_model(name: str):
    spec = SPECS[name]
    if not spec["weights"].is_file():
        raise FileNotFoundError(spec["weights"])
    if spec["kind"] == "yolo":
        from ultralytics import YOLO

        return YOLO(str(spec["weights"]))
    os.environ["RF_HOME"] = str(RF_HOME)
    from rfdetr import RFDETRLarge, RFDETRMedium

    cls = RFDETRMedium if spec["variant"] == "medium" else RFDETRLarge
    return cls(pretrain_weights=str(spec["weights"]), trust_checkpoint=True)


def infer(name: str, model, crop: Image.Image) -> list[dict]:
    spec = SPECS[name]
    if spec["kind"] == "yolo":
        image = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
        result = model.predict(
            image, imgsz=640, conf=CANDIDATE_FLOOR, classes=spec["classes"],
            max_det=100, device="cpu", verbose=False,
        )[0]
        if result.boxes is None:
            return []
        return [
            {"bbox_xyxy": [float(v) for v in box.xyxy[0]], "confidence": float(box.conf[0])}
            for box in result.boxes if int(box.cls[0]) == spec["target"]
        ]
    prediction = model.predict(crop, threshold=CANDIDATE_FLOOR, include_source_image=False)
    return [
        {"bbox_xyxy": [float(v) for v in box], "confidence": float(confidence)}
        for box, confidence, class_id in zip(prediction.xyxy, prediction.confidence, prediction.class_id)
        if int(class_id) == spec["target"]
    ]


def score(detections: list[dict], row: dict, offset=(0, 0)) -> tuple[list[dict], bool]:
    output = []
    strict_radius = STRICT_MATCH_DIAMETERS * row["expected_diameter_px"]
    association_radius = ASSOCIATION_DIAMETERS * row["expected_diameter_px"]
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        box = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
        center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        distance = math.dist(center, row["gt_xy"])
        output.append({
            "bbox_xyxy": [round(value, 3) for value in box],
            "confidence": round(detection["confidence"], 6),
            "distance_to_gt_px": round(distance, 3),
            "strict_gt_match": distance <= strict_radius,
            "association_near_gt": distance <= association_radius,
        })
    return output, any(item["strict_gt_match"] for item in output)


def baseline(name: str, row: dict) -> tuple[list[dict], bool]:
    path = FIRST / f"CASE_{row['case']:02d}" / "FIRST_PASS_CANDIDATES" / f"{name}_candidate_pool_v0.json"
    frame = load(path)["frames"][row["frame"]]
    detections = [
        {"bbox_xyxy": item["bbox_xyxy"], "confidence": item["confidence"]}
        for item in frame["detections"]
    ]
    return score(detections, row)


def render(name: str, rows: list[dict]) -> None:
    tiles = []
    colors = {8: "cyan", 16: "magenta"}
    for row in rows:
        image = Image.open(row["frame_path"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        gx, gy = row["gt_xy"]
        tx, ty = row["tap_xy"]
        draw.ellipse((gx - 7, gy - 7, gx + 7, gy + 7), outline="lime", width=3)
        draw.line((tx - 7, ty, tx + 7, ty), fill="blue", width=3)
        draw.line((tx, ty - 7, tx, ty + 7), fill="blue", width=3)
        for attempt in row["roi_attempts"]:
            draw.rectangle(attempt["crop_xyxy"], outline=colors[attempt["roi_diameters"]], width=2)
            ranked = sorted(attempt["detections"], key=lambda item: (item["strict_gt_match"], item["confidence"]), reverse=True)
            for detection in ranked[:4]:
                color = "lime" if detection["strict_gt_match"] else "orange" if detection["association_near_gt"] else "red"
                draw.rectangle(detection["bbox_xyxy"], outline=color, width=2)
        draw.rectangle((0, 0, 305, 24), fill="black")
        draw.text((5, 5), f"CASE{row['case']:02d} f{row['frame']}  {name}", fill="white")
        image.thumbnail((426, 240))
        tiles.append(np.asarray(image)[:, :, ::-1])
    width, height = 3 * 426, 4 * 240
    sheet = np.full((height, width, 3), 28, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        y, x = divmod(index, 3)
        sheet[y * 240:y * 240 + tile.shape[0], x * 426:x * 426 + tile.shape[1]] = tile
    cv2.imwrite(str(OUT / f"ROI_REDETECTION_{name}_CONTACT_SHEET.jpg"), sheet)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=tuple(SPECS), default=tuple(SPECS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source_rows = gap_rows()
    model_results = {}
    for name in args.models:
        print(f"loading {name}", flush=True)
        model = make_model(name)
        rows = []
        for source in source_rows:
            row = dict(source)
            full_detections, full_hit = baseline(name, row)
            row.update({"full_frame_raw_detections": full_detections, "full_frame_raw_hit": full_hit, "roi_attempts": []})
            image = Image.open(row["frame_path"]).convert("RGB")
            for multiplier in ROI_DIAMETERS:
                box = crop_box(row, image, multiplier)
                started = time.perf_counter()
                local = infer(name, model, image.crop(box))
                elapsed_ms = 1000 * (time.perf_counter() - started)
                detections, hit = score(local, row, box[:2])
                row["roi_attempts"].append({
                    "roi_diameters": multiplier,
                    "crop_xyxy": box,
                    "latency_ms": round(elapsed_ms, 3),
                    "detections": detections,
                    "hit": hit,
                })
            row["roi_any_hit"] = any(item["hit"] for item in row["roi_attempts"])
            rows.append(row)
        latencies = [attempt["latency_ms"] for row in rows for attempt in row["roi_attempts"]]
        model_results[name] = {
            "summary": {
                "gap_frames": len(rows),
                "full_frame_raw_hits": sum(row["full_frame_raw_hit"] for row in rows),
                "roi_any_scale_hits": sum(row["roi_any_hit"] for row in rows),
                "incremental_roi_hits": sum(row["roi_any_hit"] and not row["full_frame_raw_hit"] for row in rows),
                "roi_false_candidates": sum(
                    not detection["strict_gt_match"] for row in rows for attempt in row["roi_attempts"] for detection in attempt["detections"]
                ),
                "roi_association_neighborhood_hits": sum(
                    any(detection["association_near_gt"] for attempt in row["roi_attempts"] for detection in attempt["detections"])
                    for row in rows
                ),
                "median_latency_ms_per_crop": round(statistics.median(latencies), 3),
                "total_inference_s": round(sum(latencies) / 1000, 3),
            },
            "rows": rows,
        }
        render(name, rows)
        print(name, json.dumps(model_results[name]["summary"]), flush=True)
        del model
        gc.collect()

    keys = {(row["case"], row["frame"]) for row in source_rows}
    full_hits = {
        (row["case"], row["frame"])
        for result in model_results.values() for row in result["rows"] if row["full_frame_raw_hit"]
    }
    roi_hits = {
        (row["case"], row["frame"])
        for result in model_results.values() for row in result["rows"] if row["roi_any_hit"]
    }
    source_by_key = {(row["case"], row["frame"]): row["source"] for row in source_rows}
    global_summary = {
        "gap_frames": 11,
        "full_frame_raw_pool_hits_any_model": len(full_hits),
        "incremental_roi_hits_any_model": len(roi_hits - full_hits),
        "combined_full_or_roi_hits": len(full_hits | roi_hits),
        "unresolved_frames": len(keys - full_hits - roi_hits),
        "full_frame_raw_hit_frames": [f"CASE{case:02d}:f{frame}" for case, frame in sorted(full_hits)],
        "incremental_roi_hit_frames": [f"CASE{case:02d}:f{frame}" for case, frame in sorted(roi_hits - full_hits)],
        "unresolved_frame_ids": [f"CASE{case:02d}:f{frame}" for case, frame in sorted(keys - full_hits - roi_hits)],
        "per_source": {
            source: {
                "gaps": sum(source_by_key[key] == source for key in keys),
                "full_raw_hits": sum(source_by_key[key] == source for key in full_hits),
                "incremental_roi_hits": sum(source_by_key[key] == source for key in roi_hits - full_hits),
                "unresolved": sum(source_by_key[key] == source for key in keys - full_hits - roi_hits),
            }
            for source in sorted(set(source_by_key.values()))
        },
    }
    payload = {
        "schema_version": "P_EYE_RECOVERY_V4_TRACKER_GUIDED_ROI_REDETECTION_V1",
        "scope": "Burned 11-frame proposal-gap diagnostic only; no production or fresh-exam change.",
        "method": {
            "roi_center": "automatic TAPNext trace from the V3 direct hand-ball anchor",
            "roi_scales": [f"{value}x anchor ball diameter" for value in ROI_DIAMETERS],
            "candidate_floor": CANDIDATE_FLOOR,
            "strict_gt_match": "candidate center within 0.5 estimated ball diameters",
            "association_neighborhood": "candidate center within 1.5 estimated ball diameters; diagnostic only, not counted as recall",
            "gt_role": "post-inference scoring only",
            "identity_rule": "ROI detector outputs are proposals only; TAPNext never becomes a direct observation",
        },
        "global_summary": global_summary,
        "decision": {
            "production_integration": "REJECT_V1",
            "reason": "Only 1/11 incremental strict recovery; nine gaps remain unresolved and RF-DETR produces a large low-floor proposal burden.",
            "next_bottleneck": "motion-blurred small-ball proposal generation, plus promotion of the existing CASE07 f39 rank-10 raw candidate",
        },
        "models": model_results,
    }
    (OUT / "TRACKER_GUIDED_ROI_REDETECTION_V1.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# P-EYE Recovery V4 — tracker-guided ROI redetection", "",
        "Burned 11-frame proposal-gap diagnostic. GT is used only after inference for scoring.", "",
        "| Model | Full-frame raw hits | ROI hits | Incremental | False ROI candidates | Median CPU ms/crop |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in model_results.items():
        summary = result["summary"]
        lines.append(
            f"| {name} | {summary['full_frame_raw_hits']}/11 | {summary['roi_any_scale_hits']}/11 | "
            f"{summary['incremental_roi_hits']}/11 | {summary['roi_false_candidates']} | {summary['median_latency_ms_per_crop']} |"
        )
    lines += [
        "", "## Decision", "",
        f"- Any-model full-frame raw hit: {len(full_hits)}/11 ({global_summary['full_frame_raw_hit_frames']})",
        f"- Incremental strict ROI recovery: {len(roi_hits - full_hits)}/11 ({global_summary['incremental_roi_hit_frames']})",
        f"- Combined full/ROI coverage: {len(full_hits | roi_hits)}/11",
        f"- Unresolved: {len(keys - full_hits - roi_hits)}/11 ({global_summary['unresolved_frame_ids']})",
        "- Production decision: REJECT_V1. Do not integrate this ROI mechanism.",
        "", "CASE07 f39 is not a detector-recall failure: RF-DETR Medium already contains the true ball at raw rank 10. CASE14 f43 is the only strict incremental ROI recovery. All other gaps remain proposal-generation failures.",
    ]
    (OUT / "TRACKER_GUIDED_ROI_REDETECTION_V1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
