#!/usr/bin/env python3
"""Burned-data feasibility test for raw + temporal-tube photometric views."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch  # Must precede packages that may load sklearn DLLs on this host.
import cv2
import numpy as np
from ultralytics import YOLO


FLOOR = 0.01
REFERENCE = 0.15
GATE_DIAMETERS = 1.5
OPERATORS = (
    {"name": "raw", "kind": "raw", "rationale": "mandatory lossless baseline"},
    {"name": "clahe_c1p5_g8", "kind": "clahe", "clip": 1.5, "grid": 8, "rationale": "conservative local contrast"},
    {"name": "clahe_c2_g8", "kind": "clahe", "clip": 2.0, "grid": 8, "rationale": "reproduce prior CLAHE setting locally"},
    {"name": "clahe_c3_g8", "kind": "clahe", "clip": 3.0, "grid": 8, "rationale": "upper local-contrast probe"},
    {"name": "gamma_0p75", "kind": "gamma", "gamma": 0.75, "rationale": "moderate shadow lift"},
    {"name": "gamma_0p9", "kind": "gamma", "gamma": 0.9, "rationale": "mild shadow lift"},
    {"name": "gamma_1p15", "kind": "gamma", "gamma": 1.15, "rationale": "mild highlight suppression"},
    {"name": "contrast_1p25", "kind": "contrast", "alpha": 1.25, "rationale": "linear contrast without local histogram artifacts"},
    {"name": "unsharp_0p5", "kind": "unsharp", "amount": 0.5, "rationale": "mild edge recovery"},
    {"name": "unsharp_1p0", "kind": "unsharp", "amount": 1.0, "rationale": "stronger edge recovery bound"},
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def transformed(image: np.ndarray, operator: dict) -> np.ndarray:
    kind = operator["kind"]
    if kind == "raw":
        return image
    if kind == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(
            clipLimit=operator["clip"], tileGridSize=(operator["grid"], operator["grid"])
        ).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if kind == "gamma":
        x = np.arange(256, dtype=np.float32) / 255.0
        return cv2.LUT(image, np.rint(255 * np.power(x, operator["gamma"])).astype(np.uint8))
    if kind == "contrast":
        return np.clip((image.astype(np.float32) - 127.5) * operator["alpha"] + 127.5, 0, 255).astype(np.uint8)
    if kind == "unsharp":
        blur = cv2.GaussianBlur(image, (0, 0), 1.0)
        return cv2.addWeighted(image, 1.0 + operator["amount"], blur, -operator["amount"], 0)
    raise ValueError(kind)


def tube_view(image: np.ndarray, operator: dict, prior: list[float], diameter: float) -> np.ndarray:
    if operator["kind"] == "raw":
        return image
    enhanced = transformed(image, operator)
    mask = np.zeros(image.shape[:2], np.uint8)
    radius = max(2, round(GATE_DIAMETERS * diameter))
    cv2.circle(mask, tuple(round(v) for v in prior), radius, 255, -1)
    out = image.copy()
    out[mask != 0] = enhanced[mask != 0]
    return out


def infer(model: YOLO, image: np.ndarray, gt: list[float], diameter: float, prior: list[float]) -> dict:
    result = model.predict(image, imgsz=640, conf=0.001, classes=[0], max_det=100, device="cpu", verbose=False)[0]
    candidates = []
    if result.boxes is not None:
        for box in result.boxes:
            xyxy = [float(v) for v in box.xyxy[0]]
            center = [(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2]
            candidates.append({
                "confidence": round(float(box.conf[0]), 6),
                "center_xy": [round(v, 3) for v in center],
                "bbox_xyxy": [round(v, 3) for v in xyxy],
                "gt_match": math.dist(center, gt) <= diameter,
                "in_gate": math.dist(center, prior) <= GATE_DIAMETERS * diameter,
            })
    gated = [x for x in candidates if x["in_gate"]]
    chosen = max(gated, key=lambda x: x["confidence"], default=None)
    true = [x for x in gated if x["gt_match"]]
    best_true = max(true, key=lambda x: x["confidence"], default=None)
    global_false = [x for x in candidates if not x["gt_match"] and x["confidence"] >= FLOOR]
    gated_false = [x for x in gated if not x["gt_match"] and x["confidence"] >= FLOOR]
    return {
        "best_true_confidence": best_true["confidence"] if best_true else 0.0,
        "selected_confidence": chosen["confidence"] if chosen else 0.0,
        "selected_is_true": bool(chosen and chosen["gt_match"]),
        "selected_center_xy": chosen["center_xy"] if chosen else None,
        "global_distractors_at_0.01": len(global_false),
        "gated_distractors_at_0.01": len(gated_false),
    }


def summarize(rows: list[dict], name: str) -> dict:
    values = [row["views"][name] for row in rows]
    return {
        "true_recall_at_0.01": sum(x["best_true_confidence"] >= FLOOR for x in values),
        "true_recall_at_0.15": sum(x["best_true_confidence"] >= REFERENCE for x in values),
        "selector_true_at_0.01": sum(x["selected_is_true"] and x["selected_confidence"] >= FLOOR for x in values),
        "global_distractors_at_0.01": sum(x["global_distractors_at_0.01"] for x in values),
        "gated_distractors_at_0.01": sum(x["gated_distractors_at_0.01"] for x in values),
        "lost_raw_hits_at_0.01": sum(
            x["best_true_confidence"] < FLOOR <= row["views"]["raw"]["best_true_confidence"]
            for x, row in zip(values, rows)
        ),
    }


def best_available(row: dict) -> tuple[str, dict]:
    name = max((op["name"] for op in OPERATORS), key=lambda n: row["views"][n]["selected_confidence"])
    return name, row["views"][name]


def render_summary(output: Path, summary: dict, n: int) -> None:
    names = [op["name"] for op in OPERATORS]
    canvas = np.full((90 + 42 * len(names), 1000, 3), 255, np.uint8)
    cv2.putText(canvas, "Temporal-tube operator feasibility", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .85, (20, 20, 20), 2)
    cv2.putText(canvas, "blue=true recall@.01  red=global distractors@.01", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, .55, (70, 70, 70), 1)
    max_false = max(1, max(summary[name]["global_distractors_at_0.01"] for name in names))
    for i, name in enumerate(names):
        y = 105 + i * 42
        recall = summary[name]["true_recall_at_0.01"]
        false = summary[name]["global_distractors_at_0.01"]
        cv2.putText(canvas, name, (20, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1)
        cv2.rectangle(canvas, (230, y - 15), (230 + round(500 * recall / n), y), (190, 90, 20), -1)
        cv2.rectangle(canvas, (740, y - 15), (740 + round(220 * false / max_false), y), (30, 30, 190), -1)
        cv2.putText(canvas, f"{recall}/{n}", (650, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1)
        cv2.putText(canvas, str(false), (965, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1)
    cv2.imwrite(str(output / "SUMMARY.png"), canvas)


def render_gains(pack: Path, output: Path, rows: list[dict]) -> None:
    ranked = sorted(rows, key=lambda row: best_available(row)[1]["best_true_confidence"] - row["views"]["raw"]["best_true_confidence"], reverse=True)[:8]
    tiles = []
    for row in ranked:
        image = cv2.imread(str(pack / row["image"]))
        name, view = best_available(row)
        tile = tube_view(image, next(op for op in OPERATORS if op["name"] == name), row["temporal_prior_xy"], row["gt_apparent_diameter_px"])
        cv2.circle(tile, tuple(round(v) for v in row["gt_center_xy"]), max(4, round(row["gt_apparent_diameter_px"] / 2)), (0, 255, 0), 2)
        cv2.circle(tile, tuple(round(v) for v in row["temporal_prior_xy"]), round(GATE_DIAMETERS * row["gt_apparent_diameter_px"]), (255, 180, 0), 1)
        label = f"{row['source_group']} {name} raw={row['views']['raw']['best_true_confidence']:.3f} best={view['best_true_confidence']:.3f}"
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(tile, label, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(tile, (480, round(tile.shape[0] * 480 / tile.shape[1]))))
    if tiles:
        width = max(tile.shape[1] for tile in tiles)
        height = max(tile.shape[0] for tile in tiles)
        padded = [cv2.copyMakeBorder(tile, 0, height - tile.shape[0], 0, width - tile.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for tile in tiles]
        if len(padded) % 2:
            padded.append(np.full_like(padded[0], 255))
        sheet = cv2.vconcat([cv2.hconcat(padded[i:i + 2]) for i in range(0, len(padded), 2)])
        cv2.imwrite(str(output / "TOP_GAINS.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main(pack: Path, weights: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    predeclared = {
        "schema_version": "P_EYE_TEMPORAL_PHOTOMETRIC_ROUTER_PREDECLARATION_V1",
        "scope": "burned CLEAN25/TEST06/TEST07-derived weak-observation GT only; no fresh-exam or production claim",
        "hypothesis": "raw plus a few enhanced views limited to the frozen temporal gate can recover true proposals without paying full-frame distractor cost",
        "operators": OPERATORS,
        "thresholds": [FLOOR, REFERENCE],
        "tube_radius_ball_diameters": GATE_DIAMETERS,
        "match_radius_ball_diameters": 1.0,
        "selector": "highest-confidence candidate inside the temporal gate across raw and all predeclared views; no GT features",
        "router_go_rule": "continue only if selector improves recall@.01 over raw in at least two source groups, has zero added gated distractors@.01, and loses no raw hits",
    }
    save(output / "PREDECLARATION.json", predeclared)

    gt = [row for row in load(pack / "VERIFIED_GT.json") if row["ball_visible"] is True]
    priors = {row["annotation_id"]: [row["selected_observation"]["center_x_px"], row["selected_observation"]["center_y_px"]]
              for row in load(pack / "SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json")}
    model = YOLO(str(weights))
    rows = []
    for index, row in enumerate(gt, 1):
        image = cv2.imread(str(pack / row["image"]))
        if image is None:
            raise FileNotFoundError(pack / row["image"])
        prior = priors[row["annotation_id"]]
        views = {}
        for operator in OPERATORS:
            views[operator["name"]] = infer(model, tube_view(image, operator, prior, float(row["gt_apparent_diameter_px"])), row["gt_center_xy"], float(row["gt_apparent_diameter_px"]), prior)
        rows.append({**{key: row.get(key) for key in ("annotation_id", "case", "source_group", "frame_index", "image", "gt_center_xy", "gt_apparent_diameter_px", "occluded", "near_hand", "free_flight", "near_rim")}, "temporal_prior_xy": prior, "views": views})
        print(f"[{index:02d}/{len(gt)}] {row['annotation_id']}", flush=True)

    names = [op["name"] for op in OPERATORS]
    summary = {name: summarize(rows, name) for name in names}
    raw_recall = summary["raw"]["true_recall_at_0.01"]
    selector_hits = []
    for row in rows:
        name, selected = best_available(row)
        selector_hits.append({"annotation_id": row["annotation_id"], "source_group": row["source_group"], "view": name, **selected})
    source_rows = defaultdict(list)
    for row in rows:
        source_rows[row["source_group"]].append(row)
    by_source = {}
    improved_sources = 0
    for source, group in sorted(source_rows.items()):
        raw = sum(row["views"]["raw"]["best_true_confidence"] >= FLOOR for row in group)
        selected = sum(best_available(row)[1]["selected_is_true"] and best_available(row)[1]["selected_confidence"] >= FLOOR for row in group)
        by_source[source] = {"frames": len(group), "raw_true_at_0.01": raw, "selector_true_at_0.01": selected, "gain": selected - raw}
        improved_sources += selected > raw
    selector_recall = sum(x["selected_is_true"] and x["selected_confidence"] >= FLOOR for x in selector_hits)
    selector_gated_false = sum((not x["selected_is_true"]) and x["selected_confidence"] >= FLOOR for x in selector_hits)
    lost_raw = sum(row["views"]["raw"]["best_true_confidence"] >= FLOOR and not (best_available(row)[1]["selected_is_true"] and best_available(row)[1]["selected_confidence"] >= FLOOR) for row in rows)
    go = improved_sources >= 2 and selector_gated_false == 0 and lost_raw == 0
    decision = "PROCEED_TO_MINIMAL_ROUTER" if go else "STOP_NO_MULTI_SOURCE_EVIDENCE"
    payload = {
        "schema_version": "P_EYE_TEMPORAL_PHOTOMETRIC_ROUTER_FEASIBILITY_V1",
        "predeclaration": predeclared,
        "detector": str(weights), "device": "cpu", "visible_frames": len(rows),
        "operator_summary": summary,
        "cross_source": by_source,
        "selector": {"raw_recall_at_0.01": raw_recall, "recall_at_0.01": selector_recall, "gain": selector_recall - raw_recall, "gated_false_selections_at_0.01": selector_gated_false, "lost_raw_hits_at_0.01": lost_raw, "improved_source_groups": improved_sources},
        "decision": decision,
        "router_trained": False,
        "frames": rows,
        "selector_choices": selector_hits,
    }
    save(output / "RESULTS.json", payload)
    lines = [
        "# P-EYE temporal photometric router feasibility V1", "",
        "Burned-data offline feasibility only; CLEAN25 first pass remains frozen. No fresh exam, GEO, retraining, fine-tuning, or production changes.", "",
        f"Decision: **{decision}**", "",
        f"Raw recall@.01: {raw_recall}/{len(rows)}. Gate-conf selector: {selector_recall}/{len(rows)} (gain {selector_recall - raw_recall:+d}).",
        f"Improved source groups: {improved_sources}/{len(by_source)}. False gate selections@.01: {selector_gated_false}. Lost raw hits: {lost_raw}.", "",
        "## Operators", "", "| View | Recall@.01 | Recall@.15 | Global distractors@.01 | Gated distractors@.01 |", "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        item = summary[name]
        lines.append(f"| {name} | {item['true_recall_at_0.01']}/{len(rows)} | {item['true_recall_at_0.15']}/{len(rows)} | {item['global_distractors_at_0.01']} | {item['gated_distractors_at_0.01']} |")
    lines += ["", "## Cross-source check", "", "| Source | N | Raw | Selector | Gain |", "|---|---:|---:|---:|---:|"]
    for source, item in by_source.items():
        lines.append(f"| {source} | {item['frames']} | {item['raw_true_at_0.01']} | {item['selector_true_at_0.01']} | {item['gain']:+d} |")
    lines += ["", "## Recommendation", ""]
    if go:
        lines.append("The preregistered gate passed. A minimal observable-feature router is justified as the next isolated experiment; this run intentionally does not train it.")
    else:
        lines.append("Do not integrate or train a router. The preregistered multi-source gate failed; any learned selector would fit source identity/noise in this 23-frame burned set rather than establish generalization.")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render_summary(output, summary, len(rows))
    render_gains(pack, output, rows)
    print(json.dumps(payload["selector"], ensure_ascii=False, indent=2))
    print(decision)


def self_test() -> None:
    image = np.arange(64 * 80 * 3, dtype=np.uint8).reshape(64, 80, 3)
    prior, diameter = [40, 32], 10.0
    for operator in OPERATORS:
        view = tube_view(image, operator, prior, diameter)
        assert view.shape == image.shape and view.dtype == np.uint8
        if operator["kind"] != "raw":
            assert np.array_equal(view[0, 0], image[0, 0])
    assert len(OPERATORS) == 10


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
