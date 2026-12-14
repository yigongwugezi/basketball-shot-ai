"""Build a zero-new-label selector dataset from public TrackNet tennis frames."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS

from build_selective_localization_corruption_pilot import VARIANTS, corrupt
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS
from evidence_split_tracknet import EvidenceSplitTrackNet


def natural_key(path):
    return int(path.name.removeprefix("Clip"))


def model_input(cfg, median, context, current):
    frames = [cv2.resize(image, (cfg.width, cfg.height)).astype(np.float32) / 255
              for image in context]
    frames[-1] = cv2.resize(current, (cfg.width, cfg.height)).astype(np.float32) / 255
    stack = np.concatenate([median[None], np.stack(frames)], axis=0)
    return stack.transpose(0, 3, 1, 2).reshape(15, cfg.height, cfg.width)


def heatmap_features(heatmap, width, height):
    ay, ax = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    peak = float(heatmap[ay, ax])
    argmax = ((ax + .5) * width / heatmap.shape[1],
              (ay + .5) * height / heatmap.shape[0])
    return peak, argmax


def heatmap_uncertainty(heatmap):
    values = np.clip(heatmap.astype(np.float64), 0, None)
    total = values.sum()
    distribution = values.ravel() / total if total else np.full(values.size, 1 / values.size)
    entropy = float(-(distribution * np.log(distribution + 1e-12)).sum() /
                    np.log(distribution.size))
    y, x = np.unravel_index(int(np.argmax(values)), values.shape)
    suppressed = values.copy()
    suppressed[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = 0
    remote_margin = float(values[y, x] - suppressed.max())
    foreground_area = int(np.count_nonzero(values >= .5))
    return entropy, remote_margin, foreground_area


def load_labels(clip):
    rows = []
    with (clip / "Label.csv").open(encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if int(row["visibility"]) == 1 and index >= 3:
                rows.append((index, (int(float(row["x-coordinate"])),
                                     int(float(row["y-coordinate"])))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--anchors-per-game", type=int, default=400)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-stems", type=Path)
    parser.add_argument("--split-evidence", action="store_true")
    parser.add_argument("--mid-features", action="store_true")
    parser.add_argument("--single-game")
    args = parser.parse_args()
    assert not args.mid_features or args.split_evidence or args.split_stems
    games = ({"external": args.root / f"Dataset/{args.single_game}"} if args.single_game else
             {"train": args.root / "Dataset/game7", "development": args.root / "Dataset/game9"})
    candidates = {}
    for split, game in games.items():
        refs = [(clip, frame, xy) for clip in sorted(game.glob("Clip*"), key=natural_key)
                for frame, xy in load_labels(clip)]
        indices = np.linspace(0, len(refs) - 1, args.anchors_per_game, dtype=int)
        candidates[split] = [refs[i] for i in indices]

    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers TrackNetV3
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = MODELS.build(cfg.model).to(device).eval()
    state = torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"]
    network.load_state_dict(state)
    split_evidence = args.split_evidence or args.split_stems is not None
    if split_evidence:
        network = EvidenceSplitTrackNet(network).to(device).eval()
        if args.split_stems:
            split_state = torch.load(args.split_stems, map_location=device, weights_only=True)
            if "history_adapter" in split_state:
                network.first.history_adapter.load_state_dict(split_state["history_adapter"])
                network.first.current_adapter.load_state_dict(split_state["current_adapter"])
            else:
                network.first.history_conv.load_state_dict(split_state["history_conv"])
                network.first.current_conv.load_state_dict(split_state["current_conv"])

    results = []
    for split, refs in candidates.items():
        by_clip = defaultdict(list)
        for clip, frame, xy in refs:
            by_clip[clip].append((frame, xy))
        for clip, anchors in by_clip.items():
            images = [cv2.imread(str(path)) for path in sorted(
                clip.glob("*.jpg"), key=lambda path: int(path.stem))]
            assert images and all(image is not None for image in images)
            height, width = images[0].shape[:2]
            resized = [cv2.resize(image, (cfg.width, cfg.height)) for image in images[::5]]
            median = np.median(np.stack(resized), axis=0).astype(np.float32) / 255
            for frame, xy in anchors:
                context = images[frame - 3:frame + 1]
                currents = [corrupt(images[frame], xy, variant) for variant in VARIANTS]
                tensors = [model_input(cfg, median, context, current) for current in currents]
                batch = torch.from_numpy(np.stack(tensors)).to(device)
                with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
                    if split_evidence:
                        if args.mid_features:
                            outputs = {mode: network(batch, mode, return_features=True)
                                       for mode in ("fused", "current", "history")}
                            mode_heatmaps = {mode: output[0][:, 0].float().cpu().numpy()
                                             for mode, output in outputs.items()}
                            flat = outputs["fused"][0][:, 0].flatten(1).argmax(1)
                            heatmap_width = outputs["fused"][0].shape[-1]
                            fy = (flat // heatmap_width) // 4
                            fx = (flat % heatmap_width) // 4
                            batch_index = torch.arange(len(batch), device=device)
                            local_features = {mode: output[1][batch_index, :, fy, fx].float()
                                              for mode, output in outputs.items()}
                        else:
                            mode_heatmaps = {mode: network(batch, mode)[:, 0].float().cpu().numpy()
                                             for mode in ("fused", "current", "history")}
                    else:
                        tensors.append(model_input(cfg, median, context, images[frame - 1]))
                        flipped_median = np.ascontiguousarray(median[:, ::-1])
                        flipped_context = [cv2.flip(image, 1) for image in context]
                        tta_tensors = [model_input(cfg, flipped_median, flipped_context,
                                                   cv2.flip(current, 1))
                                       for current in currents]
                        batch = torch.from_numpy(np.stack(tensors)).to(device)
                        heatmaps = network.forward(frames=batch)[0][:, 0].float().cpu().numpy()
                        tta_batch = torch.from_numpy(np.stack(tta_tensors)).to(device)
                        tta_heatmaps = network.forward(frames=tta_batch)[0][:, 0].float().cpu().numpy()
                        cf_index = len(VARIANTS)
                        cf_peak, cf_argmax = heatmap_features(heatmaps[cf_index], width, height)
                        mode_heatmaps = {"fused": heatmaps[:cf_index]}
                        tta_heatmaps = tta_heatmaps[:, :, ::-1]
                for variant_index, (variant, heatmap) in enumerate(zip(VARIANTS, mode_heatmaps["fused"])):
                    peak, argmax = heatmap_features(heatmap, width, height)
                    entropy, remote_margin, foreground_area = heatmap_uncertainty(heatmap)
                    error = float(np.hypot(argmax[0] - xy[0], argmax[1] - xy[1]))
                    result = {
                        "split": split, "game": clip.parent.name, "clip": clip.name,
                        "frame": frame, "variant": variant, "gt_xy": list(xy),
                        "argmax_xy": list(argmax), "argmax_error_px": error,
                        "safe": variant != "out_of_view" and error <= 10,
                        "heatmap_normalized_entropy": entropy,
                        "heatmap_remote_peak_margin": remote_margin,
                        "heatmap_foreground_area": foreground_area}
                    if split_evidence:
                        current_peak, current_argmax = heatmap_features(
                            mode_heatmaps["current"][variant_index], width, height)
                        history_peak, history_argmax = heatmap_features(
                            mode_heatmaps["history"][variant_index], width, height)
                        result |= {
                            "heatmap_max": peak,
                            "current_heatmap_max": current_peak,
                            "history_heatmap_max": history_peak,
                            "current_history_disagreement_px": float(np.hypot(
                                current_argmax[0] - history_argmax[0],
                                current_argmax[1] - history_argmax[1])),
                            "fused_current_disagreement_px": float(np.hypot(
                                argmax[0] - current_argmax[0], argmax[1] - current_argmax[1])),
                            "fused_history_disagreement_px": float(np.hypot(
                                argmax[0] - history_argmax[0], argmax[1] - history_argmax[1]))}
                        if args.mid_features:
                            vectors = {mode: value[variant_index]
                                       for mode, value in local_features.items()}
                            for mode, vector in vectors.items():
                                result[f"mid_{mode}_norm"] = float(torch.linalg.vector_norm(vector))
                            for first, second in (("current", "history"), ("fused", "current"),
                                                  ("fused", "history")):
                                result[f"mid_{first}_{second}_cosine"] = float(
                                    torch.nn.functional.cosine_similarity(
                                        vectors[first][None], vectors[second][None]))
                                result[f"mid_{first}_{second}_l1"] = float(
                                    torch.mean(torch.abs(vectors[first] - vectors[second])))
                    else:
                        disagreement = float(np.hypot(argmax[0] - cf_argmax[0],
                                                      argmax[1] - cf_argmax[1]))
                        tta_peak, tta_argmax = heatmap_features(
                            tta_heatmaps[variant_index], width, height)
                        result |= {"heatmap_max": peak, "counterfactual_heatmap_max": cf_peak,
                                   "full_counterfactual_confidence_drop": peak - cf_peak,
                                   "full_counterfactual_disagreement_px": disagreement,
                                   "tta_flip_heatmap_max": tta_peak,
                                   "tta_flip_confidence_difference": peak - tta_peak,
                                   "tta_flip_disagreement_px": float(np.hypot(
                                       argmax[0] - tta_argmax[0],
                                       argmax[1] - tta_argmax[1]))}
                    results.append(result)
            print(split, clip.name, len(anchors), "anchors complete", flush=True)

    output = {"dataset": "TrackNet tennis Kaggle public", "new_human_labels": 0,
              "selector_train_game": None if args.single_game else "game7",
              "selector_development_game": None if args.single_game else "game9",
              "single_game": args.single_game,
              "anchors_per_game": args.anchors_per_game, "variants": list(VARIANTS),
              "device": device, "split_evidence": split_evidence,
              "split_stems": str(args.split_stems) if args.split_stems else None,
              "mid_features": args.mid_features,
              "results": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"device": device, "anchors": sum(len(x) for x in candidates.values()),
                      "cases": len(results), "safe": sum(row["safe"] for row in results)}))


if __name__ == "__main__":
    main()
