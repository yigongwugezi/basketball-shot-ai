"""Run the pinned BallTrack baseline densely on one OpenTTGames video."""

import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")
WEIGHTS = OFFICIAL / "checkpoints/balltrack_state_dict_only.pth"
MMENGINE_DEPS = Path(r"local/data/envs/P-EYE-01/balltrack-deps")
WIDTH, HEIGHT = 512, 288


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(MMENGINE_DEPS))
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - register official TrackNetV3
    from mmengine.registry import MODELS

    cap = cv2.VideoCapture(args.video)
    backgrounds = []
    total = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if total % 20 == 0:
            backgrounds.append(cv2.resize(frame, (WIDTH, HEIGHT)))
        total += 1
    cap.release()
    median = np.median(np.stack(backgrounds), axis=0).astype(np.float32) / 255

    network = MODELS.build(dict(type="TrackNetV3", in_dim=15, out_dim=4,
                                mixup=True, alpha=0.5, last_only=True)).eval().to("cuda")
    network.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"])

    rows = []
    pending = []

    def flush():
        if not pending:
            return
        inputs = np.stack([stack for _, stack in pending])
        with torch.inference_mode():
            maps = network.forward(frames=torch.from_numpy(inputs).to("cuda"))[0][:, 0].cpu().numpy()
        for (number, _), heatmap in zip(pending, maps):
            mask = (heatmap > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x, y, width, height = max((cv2.boundingRect(contour) for contour in contours),
                                          key=lambda box: box[2] * box[3])
                px = (x + width / 2) * 1920 / WIDTH
                py = (y + height / 2) * 1080 / HEIGHT
            else:
                px = py = None
            rows.append({"frame": number, "x": px, "y": py, "heatmap_max": float(heatmap.max())})
        pending.clear()

    cap = cv2.VideoCapture(args.video)
    recent = collections.deque(maxlen=4)
    number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        resized = cv2.resize(frame, (WIDTH, HEIGHT))
        if not recent:
            recent.extend([resized] * 3)
        recent.append(resized)
        sequence = np.stack(recent).astype(np.float32) / 255
        stack = np.concatenate([median[None], sequence], axis=0)
        pending.append((number, stack.transpose(0, 3, 1, 2).reshape(15, HEIGHT, WIDTH)))
        if len(pending) == 8:
            flush()
        number += 1
    cap.release()
    flush()
    if number != total or len(rows) != total:
        raise ValueError("video frame count changed between passes")
    result = {"video": str(Path(args.video).resolve()), "decoded_frames": total,
              "background": "median of every 20th full-video frame",
              "window": "train-aligned frames i-3,i-2,i-1,i with initial-frame repeat",
              "predictions": rows}
    Path(args.output).write_text(json.dumps(result) + "\n", encoding="utf-8")
    print("frames", total, "detections", sum(row["x"] is not None for row in rows))


if __name__ == "__main__":
    main()
