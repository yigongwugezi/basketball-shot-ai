"""Add a target-free median-background counterfactual to existing predictions."""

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

from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    rows = source["results"]

    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers TrackNetV3
    torch.set_num_threads(4)
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    network = MODELS.build(cfg.model).eval()
    network.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"])

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["video"], row["frame"])].append(row)
    cached_video = None
    frames = None
    median = None
    for (video, frame), anchor_rows in grouped.items():
        if video != cached_video:
            cap = cv2.VideoCapture(video)
            frames = []
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                frames.append(image)
            cap.release()
            resized = [cv2.resize(image, (cfg.width, cfg.height)) for image in frames[::5]]
            median = np.median(np.stack(resized), axis=0).astype(np.float32) / 255
            cached_video = video
        indices = [max(0, frame - 3 + i) for i in range(4)]
        context = [frames[i] for i in indices]
        height, width = frames[0].shape[:2]
        _, _, confidence, argmax, shape = predict(
            network, cfg, median, context, median * 255, width, height)
        for row in anchor_rows:
            disagreement = float(np.hypot(row["argmax_xy"][0] - argmax[0],
                                          row["argmax_xy"][1] - argmax[1]))
            row["median_counterfactual_heatmap_max"] = confidence
            row["median_counterfactual_argmax_xy"] = list(argmax)
            row["median_counterfactual_heatmap_shape"] = shape
            row["full_median_counterfactual_disagreement_px"] = disagreement
            row["full_median_counterfactual_confidence_drop"] = row["heatmap_max"] - confidence
        print(Path(video).stem, frame, "complete", flush=True)
    source["median_counterfactual"] = "replace target frame with target-free per-video median background"
    args.output.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
