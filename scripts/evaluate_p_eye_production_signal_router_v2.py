#!/usr/bin/env python3
"""Causal production-signal router and one official-checkpoint burned pilot."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import torch  # Must precede packages that may load sklearn DLLs on this host.
import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_p_eye_temporal_photometric_router import OPERATORS, transformed


FLOOR = 0.01
REFERENCE = 0.15
GATE_DIAMETERS = 1.5
OFFICIAL = {
    "model.py": "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE%2B%2B/model.py",
    "Epoch99.pth": "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE%2B%2B/snapshots_Zero_DCE%2B%2B/Epoch99.pth",
}
PRODUCTION_ROUTES = {
    "interaction": ["raw", "unsharp_1p0"],
    "flight": ["raw", "contrast_1p25", "clahe_c3_g8"],
    "uncertain": ["raw"],
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def fetch_official(target: Path) -> dict:
    target.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name, url in OFFICIAL.items():
        path = target / name
        request = urllib.request.Request(url, headers={"User-Agent": "P-EYE-burned-offline-audit"})
        with urllib.request.urlopen(request, timeout=30) as response:
            content = response.read()
        path.write_bytes(content)
        metadata[name] = {"url": url, "bytes": len(content), "sha256": sha256(path)}
    return metadata


def load_zero_dce(directory: Path):
    spec = importlib.util.spec_from_file_location("official_zero_dce_pp", directory / "model.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    model = module.enhance_net_nopool(1).cpu().eval()
    state = torch.load(directory / "Epoch99.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


def tube_mask(shape: tuple[int, int], prior: list[float], diameter: float) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, tuple(round(v) for v in prior), max(2, round(GATE_DIAMETERS * diameter)), 255, -1)
    return mask


def local_classic(image: np.ndarray, name: str, prior: list[float], diameter: float) -> np.ndarray:
    if name == "raw":
        return image
    operator = next(item for item in OPERATORS if item["name"] == name)
    enhanced = transformed(image, operator)
    mask = tube_mask(image.shape[:2], prior, diameter)
    out = image.copy()
    out[mask != 0] = enhanced[mask != 0]
    return out


def local_zero_dce(image: np.ndarray, model, prior: list[float], diameter: float) -> np.ndarray:
    radius = max(2, round(GATE_DIAMETERS * diameter))
    cx, cy = (round(v) for v in prior)
    x1, y1 = max(0, cx - radius), max(0, cy - radius)
    x2, y2 = min(image.shape[1], cx + radius + 1), min(image.shape[0], cy + radius + 1)
    crop = image[y1:y2, x1:x2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255).unsqueeze(0)
    with torch.no_grad():
        enhanced, _ = model(tensor)
    rgb_out = np.clip(enhanced.squeeze(0).permute(1, 2, 0).numpy() * 255, 0, 255).astype(np.uint8)
    candidate = image.copy()
    candidate[y1:y2, x1:x2] = cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR)
    mask = tube_mask(image.shape[:2], prior, diameter)
    out = image.copy()
    out[mask != 0] = candidate[mask != 0]
    return out


def infer(model: YOLO, image: np.ndarray, prior: list[float], diameter: float) -> list[dict]:
    result = model.predict(image, imgsz=640, conf=0.001, classes=[0], max_det=100, device="cpu", verbose=False)[0]
    rows = []
    if result.boxes is not None:
        for box in result.boxes:
            xyxy = [float(v) for v in box.xyxy[0]]
            center = [(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2]
            rows.append({
                "confidence": round(float(box.conf[0]), 6),
                "center_xy": [round(v, 3) for v in center],
                "bbox_xyxy": [round(v, 3) for v in xyxy],
                "in_gate": math.dist(center, prior) <= GATE_DIAMETERS * diameter,
            })
    return rows


def image_features(image: np.ndarray, prior: list[float], diameter: float) -> dict:
    mask = tube_mask(image.shape[:2], prior, diameter)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pixels = gray[mask != 0]
    lap = cv2.Laplacian(gray, cv2.CV_32F)[mask != 0]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return {
        "tube_luma_mean": round(float(np.mean(pixels)), 4),
        "tube_luma_std": round(float(np.std(pixels)), 4),
        "tube_laplacian_variance": round(float(np.var(lap)), 4),
        "tube_saturation_mean": round(float(np.mean(hsv[:, :, 1][mask != 0])), 4),
    }


def causal_state(sequence: list[dict], frame: int) -> tuple[str, dict]:
    history = [row for row in sequence if int(row["frame"]) <= frame and row.get("wrist_ball_distance_diameters") is not None]
    current = history[-1] if history and int(history[-1]["frame"]) == frame else None
    used = history[-3:]
    if current is None:
        state = "uncertain"
    elif float(current["wrist_ball_distance_diameters"]) <= 1.75:
        state = "interaction"
    elif len(used) == 3 and all(float(row["wrist_ball_distance_diameters"]) >= 1.5 for row in used):
        state = "flight"
    else:
        state = "uncertain"
    return state, {
        "current_wrist_ball_distance_diameters": None if current is None else current["wrist_ball_distance_diameters"],
        "history_frames_used": [int(row["frame"]) for row in used],
        "history_distances_used": [row["wrist_ball_distance_diameters"] for row in used],
        "future_frames_read_by_rule": False,
    }


def choose(row: dict, views: list[str]) -> dict | None:
    candidates = [{"view": name, **candidate} for name in views for candidate in row["views"][name] if candidate["in_gate"]]
    return max(candidates, key=lambda item: item["confidence"], default=None)


def annotation_state(gt: dict) -> str:
    if gt.get("free_flight") is True:
        return "flight"
    if gt.get("near_hand") is True or gt.get("occluded") is True:
        return "interaction"
    return "uncertain"


def score_strategy(rows: list[dict], gt_by_id: dict, name: str, view_policy) -> dict:
    scored, latency = [], []
    for row in rows:
        gt = gt_by_id.get(row["annotation_id"])
        if not gt or gt["ball_visible"] is not True:
            continue
        views = view_policy(row, gt)
        selected = choose(row, views)
        diameter = float(gt["gt_apparent_diameter_px"])
        selected_true = bool(selected and math.dist(selected["center_xy"], gt["gt_center_xy"]) <= diameter)
        evidence = [candidate for view in views for candidate in row["views"][view]
                    if candidate["in_gate"] and math.dist(candidate["center_xy"], gt["gt_center_xy"]) <= diameter]
        global_false = sum(candidate["confidence"] >= FLOOR and math.dist(candidate["center_xy"], gt["gt_center_xy"]) > diameter
                           for view in views for candidate in row["views"][view])
        gated_false = sum(candidate["confidence"] >= FLOOR and candidate["in_gate"] and math.dist(candidate["center_xy"], gt["gt_center_xy"]) > diameter
                          for view in views for candidate in row["views"][view])
        selected_conf = selected["confidence"] if selected else 0.0
        frame_latency = sum(row["latency_ms"][view] for view in views)
        latency.append(frame_latency)
        scored.append({
            "annotation_id": row["annotation_id"], "source_group": gt["source_group"],
            "views": views, "selected_view": None if selected is None else selected["view"],
            "selected_confidence": selected_conf, "selected_true": selected_true,
            "true_evidence_confidence": max((x["confidence"] for x in evidence), default=0.0),
            "global_false_view_candidates_at_0.01": global_false,
            "gated_false_view_candidates_at_0.01": gated_false,
            "estimated_serial_cpu_latency_ms": round(frame_latency, 3),
        })
    raw_lookup = {}
    for row in rows:
        if row["annotation_id"] not in gt_by_id or gt_by_id[row["annotation_id"]]["ball_visible"] is not True:
            continue
        raw = choose(row, ["raw"])
        gt = gt_by_id[row["annotation_id"]]
        raw_lookup[row["annotation_id"]] = bool(raw and raw["confidence"] >= FLOOR and math.dist(raw["center_xy"], gt["gt_center_xy"]) <= float(gt["gt_apparent_diameter_px"]))
    by_source = {}
    for source in sorted({x["source_group"] for x in scored}):
        items = [x for x in scored if x["source_group"] == source]
        by_source[source] = {
            "frames": len(items),
            "selected_true_at_0.01": sum(x["selected_true"] and x["selected_confidence"] >= FLOOR for x in items),
            "true_evidence_at_0.01": sum(x["true_evidence_confidence"] >= FLOOR for x in items),
            "false_gate_selections_at_0.01": sum((not x["selected_true"]) and x["selected_confidence"] >= FLOOR for x in items),
        }
    return {
        "name": name, "visible_frames": len(scored),
        "selected_true_at_0.01": sum(x["selected_true"] and x["selected_confidence"] >= FLOOR for x in scored),
        "selected_true_at_0.15": sum(x["selected_true"] and x["selected_confidence"] >= REFERENCE for x in scored),
        "true_evidence_at_0.01": sum(x["true_evidence_confidence"] >= FLOOR for x in scored),
        "false_gate_selections_at_0.01": sum((not x["selected_true"]) and x["selected_confidence"] >= FLOOR for x in scored),
        "gated_false_view_candidates_at_0.01": sum(x["gated_false_view_candidates_at_0.01"] for x in scored),
        "global_false_view_candidates_at_0.01": sum(x["global_false_view_candidates_at_0.01"] for x in scored),
        "lost_raw_hits_at_0.01": sum(raw_lookup[x["annotation_id"]] and not (x["selected_true"] and x["selected_confidence"] >= FLOOR) for x in scored),
        "cpu_latency_ms": {"median": round(statistics.median(latency), 3), "p95": round(percentile(latency, .95), 3), "mean": round(statistics.mean(latency), 3)},
        "by_source": by_source, "frames": scored,
    }


def render(output: Path, strategies: dict) -> None:
    names = ["raw", "fixed_contrast", "annotation_upper_bound", "production_signal_router", "zero_dce_pp_pilot"]
    canvas = np.full((130 + 70 * len(names), 1050, 3), 255, np.uint8)
    cv2.putText(canvas, "P-EYE production-signal router V2", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, .85, (20, 20, 20), 2)
    cv2.putText(canvas, "blue=selected true@.01   orange=median CPU ms", (25, 75), cv2.FONT_HERSHEY_SIMPLEX, .55, (70, 70, 70), 1)
    max_latency = max(strategies[name]["cpu_latency_ms"]["median"] for name in names)
    for i, name in enumerate(names):
        item = strategies[name]
        y = 125 + i * 70
        cv2.putText(canvas, name, (25, y), cv2.FONT_HERSHEY_SIMPLEX, .52, (20, 20, 20), 1)
        cv2.rectangle(canvas, (310, y - 21), (310 + round(360 * item["selected_true_at_0.01"] / 23), y), (190, 90, 20), -1)
        cv2.putText(canvas, f"{item['selected_true_at_0.01']}/23", (685, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
        cv2.rectangle(canvas, (760, y - 21), (760 + round(220 * item["cpu_latency_ms"]["median"] / max_latency), y), (20, 130, 210), -1)
        cv2.putText(canvas, f"{item['cpu_latency_ms']['median']:.1f}", (990, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1)
    cv2.imwrite(str(output / "ROUTER_V2_SUMMARY.png"), canvas)


def main(pack: Path, source: Path, weights: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    predeclared = {
        "schema_version": "P_EYE_PRODUCTION_SIGNAL_ROUTER_V2_PREDECLARATION",
        "scope": "burned weak pack only; no production mutation or qualification claim",
        "causal_state_rule": "interaction if current wrist-ball distance <=1.75D; else flight only after three current/past distances >=1.5D; otherwise uncertain",
        "future_fields_allowed": False,
        "diameter_for_gate": "current system selected_observation.apparent_short_side_px; never GT",
        "routes": PRODUCTION_ROUTES,
        "fixed_comparator": ["raw", "contrast_1p25"],
        "official_pilot": "Zero-DCE++ official RGB checkpoint, applied only inside temporal tube; raw retained",
        "thresholds": [FLOOR, REFERENCE],
    }
    save(output / "PREDECLARATION.json", predeclared)
    official_meta = fetch_official(output / "third_party" / "Zero-DCE++")
    zero_dce = load_zero_dce(output / "third_party" / "Zero-DCE++")

    manifest = load(pack / "MANIFEST.json")
    sealed = {row["annotation_id"]: row["selected_observation"] for row in load(pack / "SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json")}
    source_plan = {row["case"]: row for row in load(source / "PLAN.json")["cases"]}
    samples = []
    for case in manifest["cases"]:
        for frame in case["frames"]:
            annotation_id = f"{case['case']}__f{int(frame):06d}"
            samples.append({"annotation_id": annotation_id, "case": case["case"], "frame": int(frame)})

    detector = YOLO(str(weights))
    first = cv2.imread(str(pack / "frames" / f"{samples[0]['annotation_id']}.jpg"))
    detector.predict(first, imgsz=640, conf=0.001, classes=[0], max_det=100, device="cpu", verbose=False)
    views_to_run = ["raw", "contrast_1p25", "clahe_c3_g8", "unsharp_1p0", "zero_dce_pp"]
    inference_rows = []
    for index, sample in enumerate(samples, 1):
        image = cv2.imread(str(pack / "frames" / f"{sample['annotation_id']}.jpg"))
        observation = sealed[sample["annotation_id"]]
        prior = [float(observation["center_x_px"]), float(observation["center_y_px"])]
        diameter = max(float(observation.get("apparent_short_side_px") or 1), 1.0)
        release = load(source / "ordinary_ft" / sample["case"] / "RELEASE.json")
        sequence = release["human_ball_release"]["contact_state_sequence"]
        route_state, state_evidence = causal_state(sequence, sample["frame"])
        row = {**sample, "prior_xy": prior, "system_diameter_px": diameter,
               "production_state": route_state, "state_evidence": state_evidence,
               "image_features": image_features(image, prior, diameter), "views": {}, "latency_ms": {}}
        for view in views_to_run:
            started = time.perf_counter()
            rendered = local_zero_dce(image, zero_dce, prior, diameter) if view == "zero_dce_pp" else local_classic(image, view, prior, diameter)
            row["views"][view] = infer(detector, rendered, prior, diameter)
            row["latency_ms"][view] = round((time.perf_counter() - started) * 1000, 3)
        inference_rows.append(row)
        print(f"[{index:02d}/{len(samples)}] {sample['annotation_id']} state={route_state}", flush=True)
    save(output / "SEALED_INFERENCE.json", {
        "schema_version": "P_EYE_PRODUCTION_SIGNAL_ROUTER_V2_SEALED_INFERENCE",
        "gt_loaded": False, "views": views_to_run, "rows": inference_rows,
    })

    gt = load(pack / "VERIFIED_GT.json")
    gt_by_id = {row["annotation_id"]: row for row in gt}
    strategies = {
        "raw": score_strategy(inference_rows, gt_by_id, "raw", lambda row, _: ["raw"]),
        "fixed_contrast": score_strategy(inference_rows, gt_by_id, "fixed_contrast", lambda row, _: ["raw", "contrast_1p25"]),
        "annotation_upper_bound": score_strategy(inference_rows, gt_by_id, "annotation_upper_bound", lambda row, truth: PRODUCTION_ROUTES[annotation_state(truth)]),
        "production_signal_router": score_strategy(inference_rows, gt_by_id, "production_signal_router", lambda row, _: PRODUCTION_ROUTES[row["production_state"]]),
        "zero_dce_pp_pilot": score_strategy(inference_rows, gt_by_id, "zero_dce_pp_pilot", lambda row, _: ["raw", "zero_dce_pp"]),
        "four_view_oracle": score_strategy(inference_rows, gt_by_id, "four_view_oracle", lambda row, _: ["raw", "contrast_1p25", "clahe_c3_g8", "unsharp_1p0"]),
    }
    state_rows = []
    for row in inference_rows:
        truth = gt_by_id[row["annotation_id"]]
        if truth["ball_visible"] is not True:
            continue
        proxy = annotation_state(truth)
        state_rows.append({"annotation_id": row["annotation_id"], "source_group": truth["source_group"], "production_state": row["production_state"], "annotation_proxy": proxy, "agree": row["production_state"] == proxy, "evidence": row["state_evidence"]})
    agreement = sum(row["agree"] for row in state_rows)
    payload = {
        "schema_version": "P_EYE_PRODUCTION_SIGNAL_ROUTER_V2",
        "predeclaration": predeclared,
        "official_checkpoint": official_meta,
        "causality": {
            "router_reads": ["current and past wrist-ball distances", "current system temporal prior and apparent diameter", "current detector candidates"],
            "router_does_not_read": ["GT state", "GT center/diameter", "future relation rows", "future detector outputs"],
            "offline_replay_limitation": "the archived human-ball primitives originate from an artifact whose overall method declares causal=false/uses_future_frames=true; the V2 rule filters to <=t fields, but exact online equivalence still requires a causal production log replay",
        },
        "state_agreement": {"agree": agreement, "total": len(state_rows), "rate": round(agreement / len(state_rows), 6), "rows": state_rows},
        "strategies": strategies,
        "decision": "COLLECT_CAUSAL_ROUTER_LOGS_BEFORE_INTEGRATION",
    }
    save(output / "RESULTS.json", payload)
    lines = [
        "# P-EYE production-observable photometric router V2", "",
        "Decision: **COLLECT CAUSAL ROUTER LOGS BEFORE INTEGRATION**", "",
        "All enhancement candidates remain local to the 1.5D system temporal tube and every strategy retains raw. V2 uses the system-observed diameter for routing and gating; GT is opened only after `SEALED_INFERENCE.json` is written.", "",
        f"Causal-rule state agreement with annotation proxy: {agreement}/{len(state_rows)} ({100 * agreement / len(state_rows):.1f}%).", "",
        "| Strategy | Selected true@.01 | @.15 | False gate selections | Gated false view candidates | Raw losses | Median CPU ms | p95 CPU ms |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["raw", "fixed_contrast", "annotation_upper_bound", "production_signal_router", "zero_dce_pp_pilot", "four_view_oracle"]:
        item = strategies[name]
        lines.append(f"| {name} | {item['selected_true_at_0.01']}/23 | {item['selected_true_at_0.15']}/23 | {item['false_gate_selections_at_0.01']} | {item['gated_false_view_candidates_at_0.01']} | {item['lost_raw_hits_at_0.01']} | {item['cpu_latency_ms']['median']:.1f} | {item['cpu_latency_ms']['p95']:.1f} |")
    lines += ["", "## Production router across source", "", "| Source | N | Selected true@.01 | False gate selections |", "|---|---:|---:|---:|"]
    for source_group, item in strategies["production_signal_router"]["by_source"].items():
        lines.append(f"| {source_group} | {item['frames']} | {item['selected_true_at_0.01']} | {item['false_gate_selections_at_0.01']} |")
    lines += ["", "## Causality limitation", "", payload["causality"]["offline_replay_limitation"] + ".", "", "The correct next step is a small causal-log collection with these already-defined online primitives, not router training or production integration."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(output, strategies)
    save(output / "ARTIFACT_HASHES.json", {
        str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(output.rglob("*")) if path.is_file() and path.name != "ARTIFACT_HASHES.json"
    })
    print(json.dumps({name: {key: value for key, value in item.items() if key in {"selected_true_at_0.01", "false_gate_selections_at_0.01", "lost_raw_hits_at_0.01", "cpu_latency_ms"}} for name, item in strategies.items()}, ensure_ascii=False, indent=2))


def self_test() -> None:
    history = [{"frame": 1, "wrist_ball_distance_diameters": 2.0}, {"frame": 2, "wrist_ball_distance_diameters": 2.1}, {"frame": 3, "wrist_ball_distance_diameters": 2.2}, {"frame": 4, "wrist_ball_distance_diameters": 0.8}]
    assert causal_state(history, 2)[0] == "uncertain"
    assert causal_state(history, 3)[0] == "flight"
    assert causal_state(history, 4)[0] == "interaction"
    assert causal_state(history, 3)[1]["history_frames_used"] == [1, 2, 3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not all((args.pack, args.source, args.weights, args.output)):
            parser.error("--pack, --source, --weights and --output are required")
        main(args.pack, args.source, args.weights, args.output)
