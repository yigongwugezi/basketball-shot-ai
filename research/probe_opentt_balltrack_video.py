"""Frozen video ball-track pilot on one OpenTTGames test source."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


OFFICIAL = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack")
WEIGHTS = OFFICIAL / "checkpoints/balltrack_state_dict_only.pth"
MMENGINE_DEPS = Path(r"local/data/envs/P-EYE-01/balltrack-deps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--ball-labels", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    labels = {int(frame): point for frame, point in json.loads(Path(args.ball_labels).read_text()).items()}
    visible = sorted(frame for frame, point in labels.items() if point["x"] >= 0 and point["y"] >= 0)
    invisible = sorted(set(labels) - set(visible))
    selected_visible = sorted({visible[round(index * (len(visible) - 1) / 29)] for index in range(30)})
    selected = sorted(selected_visible + invisible)
    needed = {max(0, frame - lag) for frame in selected for lag in (0, 1, 2, 3)}

    sys.path.insert(0, str(MMENGINE_DEPS))
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - register official TrackNetV3
    from mmengine.registry import MODELS

    # Exact model and image dimensions from the pinned official config; loading
    # the full training config would import its unrelated dataset dependencies.
    image_width, image_height = 512, 288
    cap = cv2.VideoCapture(args.video)
    frames = {}
    backgrounds = []
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_number in needed or frame_number % 20 == 0:
            resized = cv2.resize(frame, (image_width, image_height))
            if frame_number in needed:
                frames[frame_number] = resized
            if frame_number % 20 == 0:
                backgrounds.append(resized)
        frame_number += 1
    cap.release()
    if needed - frames.keys():
        raise ValueError(f"selected frames outside decoded video: {sorted(needed - frames.keys())[:5]}")
    median = np.median(np.stack(backgrounds), axis=0).astype(np.float32) / 255

    network = MODELS.build(dict(type="TrackNetV3", in_dim=15, out_dim=4,
                                mixup=True, alpha=0.5, last_only=True)).eval().to("cuda")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    network.load_state_dict(state["state_dict"])
    rows = []
    for offset in range(0, len(selected), 8):
        current = selected[offset:offset + 8]
        stacks = []
        for frame in current:
            sequence = np.stack([frames[max(0, frame - lag)] for lag in (3, 2, 1, 0)]).astype(np.float32) / 255
            stack = np.concatenate([median[None], sequence], axis=0)
            stacks.append(stack.transpose(0, 3, 1, 2).reshape(15, image_height, image_width))
        tensor = torch.from_numpy(np.stack(stacks)).to("cuda")
        with torch.inference_mode():
            heatmaps = network.forward(frames=tensor)[0][:, 0].detach().cpu().numpy()
        for frame, heatmap in zip(current, heatmaps):
            mask = (heatmap > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x, y, box_width, box_height = max((cv2.boundingRect(contour) for contour in contours),
                                                  key=lambda box: box[2] * box[3])
                pred_x = (x + box_width / 2) * 1920 / image_width
                pred_y = (y + box_height / 2) * 1080 / image_height
            else:
                pred_x = pred_y = None
            point = labels[frame]
            truth_visible = point["x"] >= 0 and point["y"] >= 0
            rows.append({"frame": frame, "gt_x": point["x"], "gt_y": point["y"],
                         "gt_visible": truth_visible, "pred_x": pred_x, "pred_y": pred_y,
                         "error_px": float(np.hypot(pred_x - point["x"], pred_y - point["y"]))
                         if truth_visible and pred_x is not None else None,
                         "heatmap_max": float(heatmap.max())})
    result = {"video": str(Path(args.video).resolve()), "decoded_frames": frame_number,
              "selection": "30 evenly spaced valid ball labels plus all invalid sentinels; median every 20 video frames",
              "selected_visible": len(selected_visible), "selected_invisible": len(invisible),
              "predictions": rows}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    errors = [row["error_px"] for row in rows if row["error_px"] is not None]
    print("visible", len(selected_visible), "detected", len(errors), "within10", sum(error <= 10 for error in errors),
          "invisible", len(invisible), "withheld", sum(row["pred_x"] is None for row in rows if not row["gt_visible"]))


if __name__ == "__main__":
    main()
