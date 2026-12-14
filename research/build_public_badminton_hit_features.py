"""Extract frozen selector features at all published badminton hit frames."""

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS

from build_tracknet_selector_training_set import heatmap_features, heatmap_uncertainty, model_input
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS


SOURCE = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")


def read_csv(archive, member):
    return list(csv.DictReader(io.StringIO(archive.read(member).decode("utf-8-sig"))))


def topk_peaks(heatmap, width, height, count=10, radius=5):
    work = heatmap.copy()
    peaks = []
    for _ in range(count):
        y, x = np.unravel_index(np.argmax(work), work.shape)
        peaks.append([float((x + .5) * width / work.shape[1]),
                      float((y + .5) * height / work.shape[0])])
        work[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = -np.inf
    return peaks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("hits", "balanced_rows"), default="hits")
    parser.add_argument("--per-class", type=int, default=25)
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))["domains"]
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = MODELS.build(cfg.model).to(device).eval()
    network.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"])
    output = []
    excluded = set()
    if args.exclude:
        prior = json.loads(args.exclude.read_text(encoding="utf-8"))["results"]
        excluded = {(row["game"], row["clip"], row["frame"])
                    for row in prior if row["variant"] == "clean"}
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(SOURCE / f"{domain}.zip") as archive:
            for item in audit[domain]["clips"]:
                if not item.get("hit_file") or not item.get("ball_file"):
                    continue
                hit_rows = read_csv(archive, item["hit_file"])
                balls = {int(row["Frame"]): row for row in read_csv(archive, item["ball_file"])}
                parts = Path(item["video"]).parts
                video = SOURCE / "video_qa" / domain / parts[1] / parts[-1]
                cap = cv2.VideoCapture(str(video))
                images = []
                while True:
                    ok, image = cap.read()
                    if not ok:
                        break
                    images.append(image)
                cap.release()
                height, width = images[0].shape[:2]
                median = np.median(np.stack([cv2.resize(image, (cfg.width, cfg.height))
                                             for image in images[::5]]), axis=0).astype(np.float32) / 255
                if args.mode == "hits":
                    selected = [int(row["frame"]) for row in hit_rows
                                if int(row["player_hit"]) != 0]
                else:
                    selected = []
                    for visibility in (0, 1):
                        candidates = [int(row["Frame"]) for row in balls.values()
                                      if int(row["Visibility"]) == visibility
                                      and int(row["Frame"]) < len(images)
                                      and (parts[1], Path(parts[-1]).stem,
                                           int(row["Frame"])) not in excluded]
                        count = min(args.per_class, len(candidates))
                        selected.extend(candidates[index] for index in
                                        np.linspace(0, len(candidates) - 1, count, dtype=int))
                for frame in sorted(selected):
                    context = [images[max(0, index)] for index in range(frame - 3, frame + 1)]
                    previous = images[max(0, frame - 1)]
                    flipped_median = np.ascontiguousarray(median[:, ::-1])
                    flipped_context = [cv2.flip(image, 1) for image in context]
                    tensors = [model_input(cfg, median, context, images[frame]),
                               model_input(cfg, median, context, previous),
                               model_input(cfg, flipped_median, flipped_context,
                                           cv2.flip(images[frame], 1))]
                    with torch.inference_mode(), torch.autocast(
                            device_type=device, enabled=device == "cuda"):
                        heatmaps = network.forward(frames=torch.from_numpy(np.stack(tensors)).to(device))[0][
                            :, 0].float().cpu().numpy()
                    heatmaps[2] = heatmaps[2, :, ::-1]
                    peak, argmax = heatmap_features(heatmaps[0], width, height)
                    cf_peak, cf_argmax = heatmap_features(heatmaps[1], width, height)
                    tta_peak, tta_argmax = heatmap_features(heatmaps[2], width, height)
                    entropy, remote_margin, foreground_area = heatmap_uncertainty(heatmaps[0])
                    ball = balls[frame]
                    visible = int(ball["Visibility"]) == 1
                    gt = (int(ball["X"]), int(ball["Y"])) if visible else None
                    error = float(np.hypot(argmax[0] - gt[0], argmax[1] - gt[1])) if gt else None
                    output.append({
                        "sport": "badminton", "game": parts[1], "clip": Path(parts[-1]).stem,
                        "video": str(video), "frame": frame, "visible": visible,
                        "gt_xy": list(gt) if gt else None, "argmax_xy": list(argmax),
                        "argmax_error_px": error, "safe": bool(visible and error <= 10),
                        "heatmap_max": peak, "counterfactual_heatmap_max": cf_peak,
                        "raw_top10_argmax_xy": topk_peaks(heatmaps[0], width, height),
                        "counterfactual_top10_argmax_xy": topk_peaks(heatmaps[1], width, height),
                        "tta_top10_argmax_xy": topk_peaks(heatmaps[2], width, height),
                        "counterfactual_argmax_xy": list(cf_argmax),
                        "full_counterfactual_confidence_drop": peak - cf_peak,
                        "full_counterfactual_disagreement_px": float(np.hypot(
                            argmax[0] - cf_argmax[0], argmax[1] - cf_argmax[1])),
                        "heatmap_normalized_entropy": entropy,
                        "heatmap_remote_peak_margin": remote_margin,
                        "heatmap_foreground_area": foreground_area,
                        "tta_flip_heatmap_max": tta_peak,
                        "tta_flip_argmax_xy": list(tta_argmax),
                        "tta_flip_confidence_difference": peak - tta_peak,
                        "tta_flip_disagreement_px": float(np.hypot(
                            argmax[0] - tta_argmax[0], argmax[1] - tta_argmax[1]))})
                print(domain, parts[1], parts[-1], len(selected), args.mode, "complete", flush=True)
    args.output.write_text(json.dumps({"dataset": "Kwyoke Badminton-hit-detection",
                                       "new_human_labels": 0, "results": output}, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"device": device, "samples": len(output),
                      "visible": sum(row["visible"] for row in output),
                      "safe": sum(row["safe"] for row in output)}))


if __name__ == "__main__":
    main()
