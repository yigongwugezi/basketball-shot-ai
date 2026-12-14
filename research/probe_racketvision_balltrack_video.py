"""Frozen two-video BallTrack smoke test using safely extracted official weights."""

import csv
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS

HERE = Path(__file__).parent
OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")
WEIGHTS = OFFICIAL / "checkpoints/balltrack_state_dict_only.pth"
QA = HERE / "racketvision_video_sample_qa_2026-09-21.json"
OUT = HERE / "racketvision_balltrack_video_probe_2026-09-21.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-val", action="store_true")
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--median-all-frames", action="store_true")
    parser.add_argument("--cli-index", action="store_true")
    parser.add_argument("--qa", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    qa = args.qa or (HERE / "racketvision_balltrack_official_val_expansion_qa_2026-09-21.json"
          if args.expand else
          HERE / "racketvision_balltrack_official_val_qa_2026-09-21.json"
          if args.official_val else QA)
    out = args.output or (HERE / "racketvision_balltrack_official_val_expansion_cli_index_2026-09-21.json"
           if args.expand and args.cli_index else
           HERE / "racketvision_balltrack_official_val_cli_index_2026-09-21.json"
           if args.cli_index else
           HERE / "racketvision_balltrack_official_val_expansion_2026-09-21.json"
           if args.expand else
           HERE / "racketvision_balltrack_official_val_dense_median_2026-09-21.json"
           if args.median_all_frames else
           HERE / "racketvision_balltrack_official_val_probe_2026-09-21.json"
           if args.official_val else OUT)
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers TrackNetV3

    torch.set_num_threads(4)
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    network = MODELS.build(cfg.model).eval()
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    network.load_state_dict(checkpoint["state_dict"])
    output = []
    for sample in json.loads(qa.read_text(encoding="utf-8"))["samples"]:
        capture = cv2.VideoCapture(sample["cached_path"])
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, (cfg.width, cfg.height)))
        capture.release()
        assert len(frames) == sample["decoded_frames"]
        # Official match median is not released; this deterministic clip median is a proxy.
        median = np.median(np.stack(frames if args.median_all_frames else frames[::5]),
                           axis=0).astype(np.float32) / 255
        label_file = Path(sample.get("label_path", Path(sample["cached_path"]).parents[1] /
                          "labels" / f"{sample['match']}_{sample['rally']}_ball.csv"))
        with label_file.open(encoding="utf-8") as handle:
            labels = {int(row["Frame"]): row for row in csv.DictReader(handle)}
        predictions = []
        for frame_number in sorted(labels):
            indices = [max(0, frame_number - (4 if args.cli_index else 3) + j) for j in range(4)]
            stack = np.concatenate([median[None],
                np.stack([frames[j].astype(np.float32) / 255 for j in indices])], axis=0)
            tensor = torch.from_numpy(stack.transpose(0, 3, 1, 2).reshape(1, 15, cfg.height, cfg.width))
            with torch.inference_mode():
                heatmap = network.forward(frames=tensor)[0][0, 0].numpy()
            mask = (heatmap > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x, y, w, h = max((cv2.boundingRect(c) for c in contours), key=lambda r: r[2] * r[3])
                px = (x + w / 2) * sample["width"] / cfg.width
                py = (y + h / 2) * sample["height"] / cfg.height
                error = (float(np.hypot(px - float(labels[frame_number]["X"]),
                                        py - float(labels[frame_number]["Y"])))
                         if labels[frame_number]["Visibility"] == "1" else None)
            else:
                px = py = error = None
            predictions.append({"frame": frame_number, "gt_visibility": int(labels[frame_number]["Visibility"]),
                                "gt_x": float(labels[frame_number]["X"]),
                                "gt_y": float(labels[frame_number]["Y"]), "pred_x": px,
                                "pred_y": py, "error_px": error, "heatmap_max": float(heatmap.max())})
            print(sample.get("sport", "tabletennis"), sample.get("official_split", sample.get("split")),
                  frame_number, "visible", labels[frame_number]["Visibility"],
                  "detected", px is not None, "error_px", error, flush=True)
        output.append({"sport": sample.get("sport", "tabletennis"),
                       "split": sample.get("official_split", sample.get("split")), "match": sample["match"],
                       "rally": sample["rally"], "predictions": predictions})
        out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
