#!/usr/bin/env python3
"""Evaluate a license-clean OWLv2 hoop cue on burned cross-source clips."""
from __future__ import annotations

import json
import math
import statistics
import sys
import argparse
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import cv2
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import wrist_track_from_x2
from scripts.run_p_eye_fresh_v4_event_event_tapnext import full_pool
from scripts.run_p_eye_fresh_v5_flight_lifecycle import extend_after_visibility_loss
from scripts.run_p_eye_v5_cross_source_regression import ensure_baseline, load, render, save

MODEL = Path(r"local/data/models/owlv2-base-patch16-ensemble")
MODEL_URL = "https://huggingface.co/google/owlv2-base-patch16-ensemble"
MODEL_SHA256 = "E1E130B9E404CF91A75AD45644C1DA9D7FA5284085EECC864266A6923EFB99E7"
QUERIES = ["a basketball hoop", "a basketball rim", "a basketball backboard"]


def center(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def center_distance(a: list[float], b: list[float]) -> float:
    ax, ay = center(a)
    bx, by = center(b)
    return math.hypot(ax - bx, ay - by)


def iou(a: list[float], b: list[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def locus_affinity(candidate: dict, seed: dict, radius: float) -> float:
    a, b = candidate["xyxy"], seed["xyxy"]
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return math.exp(-center_distance(a, b) / radius - abs(math.log(area_a / area_b)))


def semantic_structure(candidate: dict, proposals: list[dict], radius: float) -> dict:
    """Score a hoop hypothesis by nearby, independently queried goal parts."""
    support = {}
    for query in QUERIES[1:]:
        compatible = [row for row in proposals
                      if row["query"] == query and center_distance(row["xyxy"], candidate["xyxy"]) <= radius]
        support[query] = max((row["confidence"] * locus_affinity(row, candidate, radius)
                              for row in compatible), default=0.0)
    return {
        "rim_support": support[QUERIES[1]],
        "backboard_support": support[QUERIES[2]],
        "semantic_structure_score": candidate["confidence"] + support[QUERIES[1]] + support[QUERIES[2]],
        "has_backboard_relation": support[QUERIES[2]] > 0.0,
    }


def select_consistent_locus(candidate_sets: list[list[dict]], radius: float) -> list[dict | None]:
    seeds = [row for rows in candidate_sets for row in rows]
    if not seeds:
        return [None] * len(candidate_sets)
    seed = max(seeds, key=lambda candidate: sum(max(
        (row.get("semantic_structure_score", row["confidence"]) * locus_affinity(row, candidate, radius) for row in rows), default=0.0
    ) for rows in candidate_sets))
    return [max(rows, key=lambda row: row.get("semantic_structure_score", row["confidence"]) * locus_affinity(row, seed, radius), default=None)
            for rows in candidate_sets]


def detect_samples(processor, model, benchmark: Path, event_frame: int, require_semantic_structure: bool = False) -> dict:
    manifest = load(benchmark / "canonical_manifest.json")
    last = int(manifest["frame_count"]) - 1
    sample_frames = sorted({max(0, event_frame - 20), event_frame, min(last, event_frame + 30)})
    paths = [benchmark / "frames" / f"frame_{frame:06d}.jpg" for frame in sample_frames]
    images = [Image.open(path).convert("RGB") for path in paths]
    inputs = processor(text=[QUERIES] * len(images), images=images, return_tensors="pt", padding=True)
    with torch.inference_mode():
        outputs = model(**inputs)
    sizes = torch.tensor([[image.height, image.width] for image in images])
    results = processor.post_process_grounded_object_detection(
        outputs=outputs, target_sizes=sizes, threshold=0.02, text_labels=[QUERIES] * len(images)
    )
    samples, hoop_sets = [], []
    for frame, result in zip(sample_frames, results):
        proposals = []
        for score, label, box in zip(result["scores"], result["text_labels"], result["boxes"]):
            proposals.append({
                "query": label,
                "confidence": float(score),
                "xyxy": [float(value) for value in box.tolist()],
            })
        hoops = [row for row in proposals if row["query"] == QUERIES[0]]
        if require_semantic_structure:
            radius = 0.10 * math.hypot(manifest["width_px"], manifest["height_px"])
            for row in hoops:
                row.update(semantic_structure(row, proposals, radius))
        hoop_sets.append(hoops)
        samples.append({"frame": frame, "selected": None, "top_proposals": sorted(
            proposals, key=lambda row: row["confidence"], reverse=True
        )[:12]})

    radius = 0.10 * math.hypot(manifest["width_px"], manifest["height_px"])
    for sample, selected_locus in zip(samples, select_consistent_locus(hoop_sets, radius)):
        sample["selected"] = selected_locus
    selected = [row["selected"] for row in samples if row["selected"]]
    if not selected:
        return {"status": "WITHHELD_NO_HOOP", "hoop_xyxy": None, "samples": samples}
    # Fixed-camera clips: coordinate medians suppress one-frame loose proposals.
    hoop = [statistics.median(row["xyxy"][axis] for row in selected) for axis in range(4)]
    spread = max(center_distance(row["xyxy"], hoop) for row in selected)
    structured_samples = sum(bool(row.get("has_backboard_relation")) for row in selected)
    stable = spread <= radius
    structured = not require_semantic_structure or structured_samples >= 2
    status = "AVAILABLE" if stable and structured else ("WITHHELD_UNSTRUCTURED" if stable else "WITHHELD_UNSTABLE")
    return {"status": status, "hoop_xyxy": hoop if status == "AVAILABLE" else None,
            "max_center_spread_px": spread, "structured_sample_count": structured_samples,
            "semantic_structure_required": require_semantic_structure, "samples": samples}


def contact_sheet(benchmark: Path, evidence: dict, old_box: list[float] | None, destination: Path) -> None:
    panels = []
    for sample in evidence["samples"]:
        path = benchmark / "frames" / f"frame_{sample['frame']:06d}.jpg"
        image = cv2.imread(str(path))
        selected = sample.get("selected")
        if selected:
            x1, y1, x2, y2 = map(round, selected["xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 255), 3)
            cv2.putText(image, f"OWLv2 {selected['confidence']:.3f}", (max(4, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 200, 255), 2)
        if old_box:
            x1, y1, x2, y2 = map(round, old_box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 160, 0), 2)
            cv2.putText(image, "old research ref", (max(4, x1), min(image.shape[0] - 6, y2 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 160, 0), 1)
        cv2.putText(image, f"frame {sample['frame']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        panels.append(image)
    target_height = 360
    panels = [cv2.resize(panel, (round(panel.shape[1] * target_height / panel.shape[0]), target_height)) for panel in panels]
    cv2.imwrite(str(destination), cv2.hconcat(panels))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION"))
    parser.add_argument("--include-withheld", action="store_true", help="Render hoop diagnostics for any case with an identity, without changing trust status.")
    parser.add_argument("--semantic-structure", action="store_true", help="Require temporal hoop hypotheses to have nearby backboard-query support in at least two samples.")
    args = parser.parse_args()
    regression = args.benchmark.resolve()
    processor = Owlv2Processor.from_pretrained(MODEL, local_files_only=True)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL, local_files_only=True).eval()
    rows = []
    for benchmark in sorted(path for path in regression.iterdir()
                            if (path / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json").is_file()
                            and (args.include_withheld or load(path / "eval" / "V5_CROSS_SOURCE" / "RESULT.json").get("status") == "V5_APPLIED")):
        eval_name = "V5_OWLV2_HOOP_STRUCTURE_ABLATION" if args.semantic_structure else "V5_OWLV2_HOOP_ABLATION"
        out = benchmark / "eval" / eval_name
        out.mkdir(parents=True, exist_ok=True)
        old = load(benchmark / "eval" / "V5_CROSS_SOURCE" / "HOOP.json")
        event = load(benchmark / "eval" / "V5_CROSS_SOURCE" / "EVENT.json")["selected"]
        event_frame = int(event["proposal_peak_frame"])
        evidence = detect_samples(processor, model, benchmark, event_frame, args.semantic_structure)
        reference = old.get("hoop_xyxy")
        if evidence.get("hoop_xyxy") and reference:
            evidence["research_reference_iou"] = iou(evidence["hoop_xyxy"], reference)
            evidence["research_reference_center_distance_px"] = center_distance(evidence["hoop_xyxy"], reference)
        save(out / "HOOP.json", evidence)
        contact_sheet(benchmark, evidence, reference, out / "HOOP_CONTACT.jpg")

        x1, x2, _ = ensure_baseline(benchmark)
        pools = full_pool(x1)
        v5_identity = load(benchmark / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json")
        _, lifecycle_wrists = wrist_track_from_x2(x2)
        strict_release = (x2.get("summary") or {}).get("strict_release_frame")
        phase_start = (min(event_frame, int(strict_release))
                       if strict_release is not None and abs(int(strict_release) - event_frame) <= 24 else event_frame)
        identity, _, _ = extend_after_visibility_loss(
            x1, v5_identity, pools, event_frame, None, evidence.get("hoop_xyxy"), lifecycle_wrists, phase_start
        )
        save(out / "IDENTITY.json", identity)
        trusted_status = (load(benchmark / "eval" / "V5_CROSS_SOURCE" / "RESULT.json").get("a2_final_gate") or {}).get("status", "WITHHELD")
        render(benchmark, identity, evidence, out / "V5_OWLV2_OVERLAY.mp4", trusted_status)
        lifecycle = identity.get("recovery_v5_flight_lifecycle") or {}
        row = {
            "benchmark": benchmark.name,
            "hoop_status": evidence["status"],
            "hoop_xyxy": evidence.get("hoop_xyxy"),
            "research_reference_iou": evidence.get("research_reference_iou"),
            "research_reference_center_distance_px": evidence.get("research_reference_center_distance_px"),
            "rim_arrival_frame": lifecycle.get("rim_arrival_frame"),
            "terminal_frame": lifecycle.get("terminal_frame"),
            "old_terminal_frame": (load(benchmark / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json").get("recovery_v5_flight_lifecycle") or {}).get("terminal_frame"),
            "track_frames": len(identity.get("track") or []),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    aggregate_name = "P_EYE_V5_OWLV2_HOOP_STRUCTURE_ABLATION_V1.json" if args.semantic_structure else "P_EYE_V5_OWLV2_HOOP_ABLATION_V1.json"
    save(regression / aggregate_name, {
        "schema_version": "P_EYE_V5_OWLV2_HOOP_STRUCTURE_ABLATION_V1" if args.semantic_structure else "P_EYE_V5_OWLV2_HOOP_ABLATION_V1",
        "model": str(MODEL), "source_url": MODEL_URL, "license": "Apache-2.0",
        "model_safetensors_size_bytes": 619918824, "model_safetensors_sha256": MODEL_SHA256,
        "selection_rule": "globally consistent hoop locus across three samples; optional semantic-structure mode adds nearby rim/backboard query support and requires backboard relation in at least two samples; coordinate median; withhold if center spread exceeds 10% image diagonal",
        "ground_truth_read_for_selection": False,
        "research_reference_used_for_diagnostic_only": True,
        "production_eligible": False,
        "cases": rows,
    })


if __name__ == "__main__":
    main()
