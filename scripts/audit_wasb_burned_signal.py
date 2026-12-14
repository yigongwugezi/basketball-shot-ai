#!/usr/bin/env python3
"""Fixed-weight, fixed-threshold diagnostic on existing burned data only.

No identity selection, GT-based proposal, or production modification. A heatmap
argmax is recorded as a diagnostic, never emitted as a qualified detection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch  # Must precede official imports that may import sklearn.
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.finetune_wasb_phone_domain_v0 import (
    SOURCE_WEIGHT, WASB, DATA, Triplets, preprocess_fit, sha256, build_model, OmegaConf,
)
from scripts.run_p_eye_01_wasb import preprocess, get_affine_transform

BENCH = Path(r"local/data/benchmarks/P-EYE-01")
EXPANSION = BENCH / "V5_CROSS_SOURCE_REGRESSION" / "BURNED_EXPANSION_V1"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(frame, variant):
    height, width = frame.shape[:2]
    if variant == "fit":
        tensor, scale, left, top = preprocess_fit(frame)
        matrix = np.array([[scale[0], 0, left], [0, scale[1], top]], dtype=np.float32)
    else:
        tensor = preprocess(frame, 512, 288)
        matrix = get_affine_transform(np.array([width / 2, height / 2], dtype=np.float32),
                                      max(height, width), 0, [512, 288])
    return tensor, matrix


def point(matrix, xy):
    return matrix[:, :2] @ np.asarray(xy) + matrix[:, 2]


def measure(heatmap, matrix, shape, gt=None):
    inverse = cv2.invertAffineTransform(matrix)
    yy, xx = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
    peak = point(inverse, [xx, yy])
    # Retain the existing strict > 0.5 connected-component proposal rule.
    count, labels = cv2.connectedComponents((heatmap > .5).astype(np.uint8))
    proposals = []
    for index in range(1, count):
        ys, xs = np.where(labels == index)
        weights = heatmap[ys, xs]
        xy = point(inverse, [np.average(xs, weights=weights), np.average(ys, weights=weights)])
        if 0 <= xy[0] < shape[1] and 0 <= xy[1] < shape[0]:
            proposals.append({"xy": xy.tolist(), "confidence": float(weights.max()), "bbox": None})
    row = {"peak_xy": peak.tolist(), "peak_confidence": float(heatmap.max()),
           "proposals": proposals, "proposal_count": len(proposals)}
    if gt is not None:
        visible = bool(gt["visible"])
        row.update({"visible": visible, "gt_xy": gt.get("xy"), "distance_px": None,
                    "proposal_distance_px": None, "gt_inside_input": None})
        if visible:
            projected = point(matrix, gt["xy"])
            row.update({"distance_px": float(np.linalg.norm(peak - gt["xy"])),
                        "proposal_distance_px": min((float(np.linalg.norm(np.array(p["xy"]) - gt["xy"]))
                                                     for p in proposals), default=None),
                        "gt_inside_input": bool(0 <= projected[0] < 512 and 0 <= projected[1] < 288)})
    return row


def summarize(rows):
    visible = [row for row in rows if row.get("visible")]
    return {"unique_frames": len(rows), "labeled_visible_frames": len(visible),
            "frames_with_proposals": sum(bool(row["proposals"]) for row in rows),
            "visible_gt_cropped": sum(row["gt_inside_input"] is False for row in visible),
            "argmax_within_16_image_px": sum(row["distance_px"] <= 16 for row in visible),
            "argmax_within_32_image_px": sum(row["distance_px"] <= 32 for row in visible),
            "proposal_within_16_image_px": sum(row["proposal_distance_px"] is not None and row["proposal_distance_px"] <= 16 for row in visible),
            "negative_frames_with_proposals": sum(row.get("visible") is False and bool(row["proposals"]) for row in rows),
            "maximum_confidence": max((row["peak_confidence"] for row in rows), default=None)}


def labeled_groups():
    val = Triplets("val")
    groups = {}
    for triplet in val.rows:
        center = triplet[1]
        label = (center.parents[1] / "labels" / (center.stem + ".txt")).read_text().strip()
        frame = cv2.imread(str(center))
        xy = None
        if label:
            _, cx, cy, _, _ = map(float, label.split())
            xy = [cx * frame.shape[1], cy * frame.shape[0]]
        key = "VAL_" + center.stem.rsplit("__", 1)[0]
        groups.setdefault(key, []).append((int(center.stem.rsplit("__", 1)[1]), triplet,
                                          {"visible": bool(label), "xy": xy}))
    clean = BENCH / "CLEAN25_V0"
    for case in load(clean / "P_EYE_RECOVERY_V2" / "POST_RELEASE_BALL_GT_V1.json")["cases"]:
        paths = sorted((clean / "P_EYE_FIRST_PASS_V1" / f"CASE_{case['case']:02d}" / "frames").glob("frame_*.jpg"))
        groups[f"CLEAN25_{case['case']:02d}"] = [
            (int(label["frame"]), [paths[min(max(int(label["frame"]) + delta, 0), len(paths) - 1)] for delta in (-1, 0, 1)],
             {"visible": label["visibility"] == "VISIBLE", "xy": label.get("center_xy")})
            for label in case["frames"]]
    return groups


def v7_groups():
    # Restrict to the 23 already published/burned cases, not other available videos.
    evidence = load(EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json")
    allowed = {row["case"] for row in evidence["cases"]}
    groups = {}
    for result in EXPANSION.rglob("V7_CONSERVATIVE_ARBITRATION_ABLATION/RESULT.json"):
        case = result.parents[2]
        if case.name not in allowed:
            continue
        if case.name in groups:
            raise ValueError(f"Duplicate V7 case: {case.name}")
        paths = sorted((case / "frames").glob("frame_*.jpg"))
        assert len(paths) == load(case / "canonical_manifest.json")["frame_count"]
        groups[case.name] = [(index, [paths[min(max(index + d, 0), len(paths) - 1)] for d in (-1, 0, 1)], None)
                             for index in range(len(paths))]
    assert set(groups) == allowed, (set(groups), allowed)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("labeled", "v7"), default="labeled")
    parser.add_argument("--variants", nargs="+", choices=("legacy", "fit"), default=["legacy", "fit"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weight", type=Path, default=SOURCE_WEIGHT)
    parser.add_argument("--restore-bn-statistics", action="store_true",
                        help="Diagnostic only: keep learned parameters, restore official BN running statistics")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = OmegaConf.load(WASB / "src" / "configs" / "model" / "wasb.yaml")
    model = build_model(OmegaConf.create({"model": cfg}))
    model.load_state_dict(torch.load(args.weight, map_location="cpu", weights_only=False)["model_state_dict"])
    restored = []
    effective_weight = args.weight
    if args.restore_bn_statistics:
        original = torch.load(SOURCE_WEIGHT, map_location="cpu", weights_only=False)["model_state_dict"]
        current = model.state_dict()
        restored = [key for key in current if key.endswith(("running_mean", "running_var", "num_batches_tracked"))]
        assert restored
        for key in restored:
            current[key] = original[key].clone()
        model.load_state_dict(current)
        effective_weight = args.output / "effective_bn_restored.pth.tar"
        torch.save({"model_state_dict": current, "restored_bn_statistics": restored,
                    "learned_weight_sha256": sha256(args.weight), "bn_source_sha256": sha256(SOURCE_WEIGHT)}, effective_weight)
    model.eval()
    groups = labeled_groups() if args.scope == "labeled" else v7_groups()
    report = {"scope": args.scope, "burned_only": True, "weight": str(effective_weight), "sha256": sha256(effective_weight),
              "learned_weight": str(args.weight), "restored_bn_statistics": restored,
              "protocol": "center output once per unique frame; original-image pixel distances; confidence > 0.5; offline +/-1 frame context",
              "argmax_is_detection": False, "identity_ablation_completed": False, "cases": []}
    save(args.output / "MANIFEST.json", report)
    started = time.monotonic()
    with torch.inference_mode():
        for case, samples in groups.items():
            for variant in args.variants:
                rows, cache = [], {}
                for frame_id, paths, gt in samples:
                    for path in paths:
                        if path not in cache:
                            image = cv2.imread(str(path))
                            if image is None:
                                raise FileNotFoundError(path)
                            tensor, matrix = prepare(image, variant)
                            cache[path] = tensor, matrix, image.shape
                    images = torch.cat([cache[path][0] for path in paths]).unsqueeze(0)
                    heatmap = torch.sigmoid(model(images)[0])[0, 1].cpu().numpy()
                    row = measure(heatmap, cache[paths[1]][1], cache[paths[1]][2], gt)
                    rows.append({"frame": frame_id, **row})
                    # Keep only recent frames. Whole-video tensor caches are large on CPU.
                    cache = {path: cache[path] for path in paths}
                result = {"case": case, "variant": variant, "summary": summarize(rows), "rows": rows}
                save(args.output / f"{case}_{variant}.json", result)
                report["cases"].append({k: result[k] for k in ("case", "variant", "summary")})
                report["elapsed_s"] = time.monotonic() - started
                save(args.output / "MANIFEST.json", report)
                print(json.dumps(report["cases"][-1]), flush=True)
    report["status"] = "COMPLETE"
    save(args.output / "MANIFEST.json", report)


if __name__ == "__main__":
    main()
