"""Evaluate the released RacketVision BallTrack baseline on controlled corruptions."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS

from build_selective_localization_corruption_pilot import REPORT as INPUT, VARIANTS, corrupt


HERE = Path(__file__).resolve().parent
OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")
WEIGHTS = OFFICIAL / "checkpoints/balltrack_state_dict_only.pth"
OUTPUT = HERE / "selective_localization_balltrack_corruption_pilot_2026-09-27.json"


def predict(network, cfg, median, frames, current, width, height):
    resized = [cv2.resize(frame, (cfg.width, cfg.height)).astype(np.float32) / 255 for frame in frames]
    resized[-1] = cv2.resize(current, (cfg.width, cfg.height)).astype(np.float32) / 255
    stack = np.concatenate([median[None], np.stack(resized)], axis=0)
    tensor = torch.from_numpy(stack.transpose(0, 3, 1, 2).reshape(1, 15, cfg.height, cfg.width))
    with torch.inference_mode():
        heatmap = network.forward(frames=tensor)[0][0, 0].numpy()
    ay, ax = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    argmax = ((ax + 0.5) * width / cfg.width, (ay + 0.5) * height / cfg.height)
    peak = float(heatmap[ay, ax])
    positive = np.clip(heatmap, 0, None)
    probabilities = positive.ravel() / max(float(positive.sum()), 1e-12)
    entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum() / np.log(probabilities.size))
    without_peak = heatmap.copy()
    without_peak[max(0, ay - 5):ay + 6, max(0, ax - 5):ax + 6] = -np.inf
    shape = {"entropy": entropy,
             "second_peak_ratio": float(max(0, without_peak.max()) / max(peak, 1e-12)),
             "half_peak_area_fraction": float(np.mean(heatmap >= peak * .5))}
    mask = (heatmap > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, peak, argmax, shape
    x, y, w, h = max((cv2.boundingRect(c) for c in contours), key=lambda r: r[2] * r[3])
    return ((x + w / 2) * width / cfg.width,
            (y + h / 2) * height / cfg.height,
            peak, argmax, shape)


def compute_risk_coverage(results, score):
    ordered = sorted(results, key=lambda row: row[score], reverse=True)
    failures = [row["variant"] == "out_of_view" or row["argmax_error_px"] > 10 for row in ordered]
    risks = [sum(failures[:k]) / k for k in range(1, len(failures) + 1)]
    return {"aurc": statistics.mean(risks),
            "risk_at_25pct": risks[round(len(risks) * .25) - 1],
            "risk_at_50pct": risks[round(len(risks) * .50) - 1],
            "risk_at_75pct": risks[round(len(risks) * .75) - 1],
            "risk_at_100pct": risks[-1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors-per-video", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    assert args.anchors_per_video > 0
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers TrackNetV3

    torch.set_num_threads(4)
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    network = MODELS.build(cfg.model).eval()
    network.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"])
    protocol = json.loads(INPUT.read_text(encoding="utf-8"))
    if args.anchors_per_video > 1:
        expanded = []
        for sample in protocol["samples"]:
            visible = [row for row in csv.DictReader(Path(sample["label"]).open(encoding="utf-8-sig"))
                       if int(row["Visibility"]) == 1]
            assert len(visible) >= args.anchors_per_video
            indices = np.linspace(0, len(visible) - 1, args.anchors_per_video + 2, dtype=int)[1:-1]
            assert len(set(indices)) == args.anchors_per_video
            for index in indices:
                row = visible[index]
                expanded.append(sample | {"frame": int(row["Frame"]),
                                          "human_xy": [int(row["X"]), int(row["Y"])]})
        protocol["samples"] = expanded
    results = []
    for sample in protocol["samples"]:
        cap = cv2.VideoCapture(sample["video"])
        original = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            original.append(image)
        cap.release()
        frame = sample["frame"]
        assert frame < len(original)
        resized_for_median = [cv2.resize(image, (cfg.width, cfg.height)) for image in original[::5]]
        median = np.median(np.stack(resized_for_median), axis=0).astype(np.float32) / 255
        indices = [max(0, frame - 3 + i) for i in range(4)]
        context = [original[i] for i in indices]
        for variant in VARIANTS:
            current = corrupt(original[frame], sample["human_xy"], variant)
            px, py, confidence, argmax, temporal_shape = predict(
                network, cfg, median, context, current,
                sample["decoded_width"], sample["decoded_height"])
            _, _, appearance_confidence, appearance_argmax, appearance_shape = predict(
                network, cfg, median, [current] * 4, current,
                sample["decoded_width"], sample["decoded_height"])
            _, _, counterfactual_confidence, counterfactual_argmax, counterfactual_shape = predict(
                network, cfg, median, context, context[-2],
                sample["decoded_width"], sample["decoded_height"])
            error = (float(np.hypot(px - sample["human_xy"][0], py - sample["human_xy"][1]))
                     if px is not None and protocol["variant_semantics"][variant]["location_error_scored"] else None)
            argmax_error = (float(np.hypot(argmax[0] - sample["human_xy"][0],
                                           argmax[1] - sample["human_xy"][1]))
                            if protocol["variant_semantics"][variant]["location_error_scored"] else None)
            disagreement = float(np.hypot(argmax[0] - appearance_argmax[0],
                                          argmax[1] - appearance_argmax[1]))
            counterfactual_disagreement = float(np.hypot(
                argmax[0] - counterfactual_argmax[0],
                argmax[1] - counterfactual_argmax[1]))
            results.append({"sport": sample["sport"], "video": sample["video"], "frame": frame,
                            "variant": variant, "gt_xy": sample["human_xy"], "reported": px is not None,
                            "pred_xy": [px, py] if px is not None else None,
                            "error_px": error, "argmax_xy": list(argmax),
                            "argmax_error_px": argmax_error, "heatmap_max": confidence,
                            "appearance_heatmap_max": appearance_confidence,
                            "appearance_argmax_xy": list(appearance_argmax),
                            "temporal_heatmap_shape": temporal_shape,
                            "appearance_heatmap_shape": appearance_shape,
                            "temporal_appearance_disagreement_px": disagreement,
                            "counterfactual_heatmap_max": counterfactual_confidence,
                            "counterfactual_argmax_xy": list(counterfactual_argmax),
                            "counterfactual_heatmap_shape": counterfactual_shape,
                            "full_counterfactual_disagreement_px": counterfactual_disagreement,
                            "full_counterfactual_confidence_drop": confidence - counterfactual_confidence,
                            "min_direct_temporal_score": min(confidence, appearance_confidence),
                            "agreement_penalized_score": min(confidence, appearance_confidence)
                            * float(np.exp(-disagreement / 20))})
        args.output.write_text(json.dumps({"partial_results": results}, indent=2) + "\n", encoding="utf-8")
        print(sample["sport"], Path(sample["video"]).stem, frame, "complete", flush=True)

    summary = {}
    grouped = defaultdict(list)
    for row in results:
        grouped[row["variant"]].append(row)
    for variant, rows in grouped.items():
        errors = [row["error_px"] for row in rows if row["error_px"] is not None]
        summary[variant] = {"samples": len(rows), "reports": sum(row["reported"] for row in rows),
                            "report_rate": sum(row["reported"] for row in rows) / len(rows),
                            "within_10px": sum(error <= 10 for error in errors),
                            "mean_error_when_scored_px": statistics.mean(errors) if errors else None,
                            "median_error_when_scored_px": statistics.median(errors) if errors else None,
                            "mean_heatmap_max": statistics.mean(row["heatmap_max"] for row in rows)}
    risk_coverage = {score: compute_risk_coverage(results, score) for score in
                     ("heatmap_max", "appearance_heatmap_max", "min_direct_temporal_score",
                      "agreement_penalized_score")}
    output = {"protocol": args.output.name, "input": INPUT.name, "baseline": "official RacketVision BallTrack",
              "temporal_intervention": "three preceding frames clean; target frame corrupted",
              "anchors_per_video": args.anchors_per_video,
              "threshold": 0.5, "results": results, "summary": summary,
              "risk_coverage_failure": "temporal argmax error >10px or out_of_view",
              "risk_coverage": risk_coverage}
    assert len(results) == 15 * args.anchors_per_video * len(VARIANTS)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
