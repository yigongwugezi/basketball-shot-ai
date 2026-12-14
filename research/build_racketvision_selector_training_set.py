"""Extract counterfactual selector features from a fixed RacketVision train subset."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS

from build_selective_localization_corruption_pilot import VARIANTS, corrupt
from build_tracknet_selector_training_set import heatmap_features, heatmap_uncertainty, model_input
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--anchors-per-clip", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest.get("files")
    source_split = manifest.get("official_split", "train")
    if items is None:
        source_split = "val"
        items = [{"sport": sample["sport"],
                  "match": sample.get("match", Path(sample["video"]).stem.rsplit("_", 1)[0]),
                  "rally": sample.get("rally", Path(sample["video"]).stem.rsplit("_", 1)[-1]),
                  "video": sample["video"], "label": sample["label"]}
                 for sample in manifest["samples"]]

    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers TrackNetV3
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = MODELS.build(cfg.model).to(device).eval()
    network.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"])

    results = []
    for item in items:
        cap = cv2.VideoCapture(item["video"])
        images = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            images.append(image)
        cap.release()
        height, width = images[0].shape[:2]
        with Path(item["label"]).open(encoding="utf-8-sig") as handle:
            visible = [(int(row["Frame"]), (int(row["X"]), int(row["Y"])))
                       for row in csv.DictReader(handle)
                       if int(row["Visibility"]) == 1 and int(row["Frame"]) >= 3
                       and int(row["Frame"]) < len(images)]
        count = min(args.anchors_per_clip, len(visible))
        indices = np.linspace(0, len(visible) - 1, count, dtype=int)
        anchors = [visible[index] for index in indices]
        resized = [cv2.resize(image, (cfg.width, cfg.height)) for image in images[::5]]
        median = np.median(np.stack(resized), axis=0).astype(np.float32) / 255
        for frame, xy in anchors:
            context = images[frame - 3:frame + 1]
            currents = [corrupt(images[frame], xy, variant) for variant in VARIANTS]
            tensors = [model_input(cfg, median, context, current) for current in currents]
            tensors.append(model_input(cfg, median, context, images[frame - 1]))
            flipped_median = np.ascontiguousarray(median[:, ::-1])
            flipped_context = [cv2.flip(image, 1) for image in context]
            tta_tensors = [model_input(cfg, flipped_median, flipped_context, cv2.flip(current, 1))
                           for current in currents]
            batch = torch.from_numpy(np.stack(tensors)).to(device)
            with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
                heatmaps = network.forward(frames=batch)[0][:, 0].float().cpu().numpy()
                tta_batch = torch.from_numpy(np.stack(tta_tensors)).to(device)
                tta_heatmaps = network.forward(frames=tta_batch)[0][:, 0].float().cpu().numpy()
            cf_index = len(VARIANTS)
            cf_peak, cf_argmax = heatmap_features(heatmaps[cf_index], width, height)
            tta_heatmaps = tta_heatmaps[:, :, ::-1]
            for variant_index, (variant, heatmap) in enumerate(zip(VARIANTS, heatmaps[:cf_index])):
                peak, argmax = heatmap_features(heatmap, width, height)
                entropy, remote_margin, foreground_area = heatmap_uncertainty(heatmap)
                error = float(np.hypot(argmax[0] - xy[0], argmax[1] - xy[1]))
                disagreement = float(np.hypot(argmax[0] - cf_argmax[0],
                                              argmax[1] - cf_argmax[1]))
                tta_peak, tta_argmax = heatmap_features(tta_heatmaps[variant_index], width, height)
                results.append({
                    "split": source_split, "sport": item["sport"],
                    "game": item["match"], "clip": item["rally"], "video": item["video"],
                    "frame": frame, "variant": variant, "gt_xy": list(xy),
                    "argmax_xy": list(argmax), "argmax_error_px": error,
                    "heatmap_max": peak, "counterfactual_heatmap_max": cf_peak,
                    "full_counterfactual_confidence_drop": peak - cf_peak,
                    "full_counterfactual_disagreement_px": disagreement,
                    "heatmap_normalized_entropy": entropy,
                    "heatmap_remote_peak_margin": remote_margin,
                    "heatmap_foreground_area": foreground_area,
                    "tta_flip_heatmap_max": tta_peak,
                    "tta_flip_confidence_difference": peak - tta_peak,
                    "tta_flip_disagreement_px": float(np.hypot(
                        argmax[0] - tta_argmax[0], argmax[1] - tta_argmax[1])),
                    "safe": variant != "out_of_view" and error <= 10})
        print(item["sport"], item["match"], item["rally"], len(anchors), "anchors complete", flush=True)

    output = {"dataset": manifest.get("dataset", "RacketVision"),
              "revision": manifest.get("revision", manifest.get("dataset_revision")),
              "official_split": source_split, "new_human_labels": 0,
              "anchors_per_clip": args.anchors_per_clip, "results": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"device": device, "anchors": len(results) // len(VARIANTS),
                      "cases": len(results), "safe": sum(row["safe"] for row in results)}))


if __name__ == "__main__":
    main()
