"""Extract paired frozen encoder vectors at the full prediction location."""

import argparse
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
from build_tracknet_selector_training_set import model_input
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selector-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.selector_data.read_text(encoding="utf-8"))["results"]
    anchors = {(row["split"], row["game"], row["clip"], row["frame"]): row
               for row in source if row["variant"] == "clean"}
    rows_by_key = {(row["split"], row["game"], row["clip"], row["frame"], row["variant"]): row
                   for row in source}

    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = MODELS.build(cfg.model).to(device).eval()
    network.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"])
    captured = []
    hook = network.down_block_3.register_forward_hook(lambda _m, _i, output: captured.append(output))

    grouped = defaultdict(list)
    for key, row in anchors.items():
        grouped[key[:3]].append((key[3], tuple(row["gt_xy"])))
    output = []
    try:
        for (split, game, clip_name), clip_anchors in grouped.items():
            clip = args.root / "Dataset" / game / clip_name
            images = [cv2.imread(str(path)) for path in sorted(
                clip.glob("*.jpg"), key=lambda path: int(path.stem))]
            height, width = images[0].shape[:2]
            resized = [cv2.resize(image, (cfg.width, cfg.height)) for image in images[::5]]
            median = np.median(np.stack(resized), axis=0).astype(np.float32) / 255
            for frame, xy in sorted(clip_anchors):
                context = images[frame - 3:frame + 1]
                currents = [corrupt(images[frame], xy, variant) for variant in VARIANTS]
                tensors = [model_input(cfg, median, context, current) for current in currents]
                tensors.append(model_input(cfg, median, context, images[frame - 1]))
                captured.clear()
                with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
                    heatmaps = network.forward(frames=torch.from_numpy(np.stack(tensors)).to(device))[0][:, 0]
                features = captured[0].float().cpu().numpy()
                heatmaps = heatmaps.float().cpu().numpy()
                for index, variant in enumerate(VARIANTS):
                    y, x = np.unravel_index(int(np.argmax(heatmaps[index])), heatmaps[index].shape)
                    fy = min(features.shape[2] - 1, int((y + .5) * features.shape[2] / heatmaps.shape[1]))
                    fx = min(features.shape[3] - 1, int((x + .5) * features.shape[3] / heatmaps.shape[2]))
                    original = rows_by_key[(split, game, clip_name, frame, variant)]
                    if abs(float(heatmaps[index, y, x]) - original["heatmap_max"]) > 2e-3:
                        raise AssertionError("feature extraction changed the frozen prediction")
                    output.append({key: original[key] for key in (
                        "split", "game", "clip", "frame", "variant", "safe", "heatmap_max")})
                    output[-1]["mid_full"] = features[index, :, fy, fx].astype(np.float16).tolist()
                    output[-1]["mid_counterfactual"] = features[-1, :, fy, fx].astype(np.float16).tolist()
            print(split, clip_name, len(clip_anchors), "anchors complete", flush=True)
    finally:
        hook.remove()
    args.output.write_text(json.dumps({"dataset": "TrackNet tennis Kaggle public",
                                       "new_human_labels": 0, "results": output}) + "\n",
                           encoding="utf-8")
    print(json.dumps({"device": device, "cases": len(output)}))


if __name__ == "__main__":
    main()
