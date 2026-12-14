"""Run a compact SAM2++ probe on one TAG video and save frame-level evidence."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from natsort import natsorted
from PIL import Image

from sam2_plus.build_sam import build_sam2_video_predictor_plus


CONFIG = "configs/sam2.1/sam2.1_hiera_b+_predmasks_decoupled_MAME.yaml"


def bbox(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def box_iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float(a is None and b is None)
    x0, y0 = np.maximum(a[:2], b[:2])
    x1, y1 = np.minimum(a[2:], b[2:])
    inter = max(float(x1 - x0), 0) * max(float(y1 - y0), 0)
    area_a = max(float(a[2] - a[0]), 0) * max(float(a[3] - a[1]), 0)
    area_b = max(float(b[2] - b[0]), 0) * max(float(b[3] - b[1]), 0)
    union = area_a + area_b - inter
    return inter / union if union else 1.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--task", choices=("mask", "box", "point"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()

    video_dir = args.data_root / "JPEGImages" / args.video_id
    annotation_dir = args.data_root / "Annotations" / args.video_id
    frame_names = natsorted([p.name for p in video_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    annotation_paths = natsorted(annotation_dir.glob("*.png"), key=lambda p: p.name)
    if len(frame_names) != len(annotation_paths):
        raise RuntimeError(f"frame/annotation mismatch: {len(frame_names)} != {len(annotation_paths)}")

    points = np.load(args.data_root / "Points" / f"{args.video_id}.npz")
    trajectories = points["trajs_2d"].astype(np.float32)
    visibles = points["visibs"].astype(bool)
    if len(trajectories) != len(frame_names):
        raise RuntimeError(f"point/frame mismatch: {len(trajectories)} != {len(frame_names)}")

    predictor = build_sam2_video_predictor_plus(
        config_file=CONFIG,
        ckpt_path=str(args.checkpoint),
        apply_postprocessing=False,
        hydra_overrides_extra=["++model.non_overlap_masks=false"],
        vos_optimized=False,
        task=args.task,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(
            video_path=str(video_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=True,
        )
        height, width = state["video_height"], state["video_width"]
        first_mask = np.asarray(Image.open(annotation_paths[0])) > 0

        if args.task == "mask":
            predictor.add_new_mask(state, frame_idx=0, obj_id=0, mask=first_mask)
        elif args.task == "box":
            first_box = bbox(first_mask)
            if first_box is None:
                raise RuntimeError("first-frame mask is empty")
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=0, box=first_box)
        else:
            # The frozen protocol follows the official minimal example and evaluates
            # trajectory zero. Other trajectories are not needed by the selector.
            for obj_id in range(1):
                if not visibles[0, obj_id]:
                    raise RuntimeError(f"point {obj_id} is invisible on prompt frame")
                predictor.add_new_points_and_generate_gaussian_mask(
                    state,
                    frame_idx=0,
                    obj_id=obj_id,
                    points=trajectories[0, obj_id][None],
                    labels=np.array([1]),
                    radius=5,
                    sigma=2,
                )

        with args.output.open("w", encoding="utf-8") as output:
            for frame_idx, obj_ids, logits, boxes, object_scores in predictor.propagate_in_video(
                state, max_frame_num_to_track=args.max_frames
            ):
                gt_mask = np.asarray(Image.open(annotation_paths[frame_idx])) > 0
                gt_box = bbox(gt_mask)
                for position, obj_id in enumerate(obj_ids):
                    logit = logits[position].squeeze().float()
                    pred_mask = (logit > 0).cpu().numpy()
                    score = float(object_scores[position].squeeze().float().cpu())
                    row = {
                        "video_id": args.video_id,
                        "task": args.task,
                        "frame_idx": frame_idx,
                        "obj_id": int(obj_id),
                        "object_score_logit": score,
                        "object_probability": 1 / (1 + math.exp(-max(min(score, 50), -50))),
                        "predicted_area_fraction": float(pred_mask.mean()),
                        "mask_logit_max": float(logit.max().cpu()),
                        "predicted_mask_box_xyxy": (
                            bbox(pred_mask).tolist() if bbox(pred_mask) is not None else None
                        ),
                    }
                    if args.task == "mask":
                        row["mask_iou"] = mask_iou(pred_mask, gt_mask)
                    elif args.task == "box":
                        pred_box = boxes[position].squeeze().float().cpu().numpy()
                        row["box_iou"] = box_iou(pred_box, gt_box)
                        row["predicted_box_xyxy"] = pred_box.tolist()
                    else:
                        flat_index = int(torch.argmax(logit).cpu())
                        y, x = divmod(flat_index, width)
                        gt_point = trajectories[frame_idx, int(obj_id)]
                        error = float(np.linalg.norm(np.array([x, y]) - gt_point))
                        row.update(
                            gt_visible=bool(visibles[frame_idx, int(obj_id)]),
                            point_error_px=error,
                            point_error_diagonal=error / math.hypot(width, height),
                            predicted_point_xy=[x, y],
                        )
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
