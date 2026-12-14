#!/usr/bin/env python3
"""Measure pretrained WASB-family heatmap signal at burned true-ball points.

Diagnostic only: this does not tune a threshold or emit detector observations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf


ROOT = Path(r"local/data/model_zoo/P-EYE-01/WASB-SBDT")
DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
GT_PATH = DATA / "P_EYE_RECOVERY_V2" / "POST_RELEASE_BALL_GT_V1.json"
OUT_PATH = DATA / "P_EYE_RECOVERY_V2" / "WASB_FAMILY_HEATMAP_SIGNAL_V1.json"
sys.path.insert(0, str(ROOT / "src"))

from models import build_model  # noqa: E402
from utils.image import affine_transform, get_affine_transform  # noqa: E402

from run_p_eye_01_wasb import MODELS, preprocess  # noqa: E402


MODEL_IDS = ("wasb", "tracknetv2")


def gt_to_heatmap(xy: list[float], frame: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    transform = get_affine_transform(
        np.array([w / 2, h / 2], dtype=np.float32),
        max(h, w),
        0,
        [heatmap.shape[1], heatmap.shape[0]],
    )
    return affine_transform(np.asarray(xy, dtype=np.float32), transform)


def heatmap_to_frame(xy: np.ndarray, frame: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    transform = get_affine_transform(
        np.array([w / 2, h / 2], dtype=np.float32),
        max(h, w),
        0,
        [heatmap.shape[1], heatmap.shape[0]],
        inv=1,
    )
    return affine_transform(xy, transform)


def summarize(rows: list[dict]) -> dict:
    distances = np.asarray([row["global_peak_distance_px"] for row in rows])
    ratios = np.asarray([row["gt_neighborhood_to_global_ratio"] for row in rows])
    percentiles = np.asarray([row["gt_neighborhood_percentile"] for row in rows])
    return {
        "labeled_frames": len(rows),
        "global_peak_within_16px": int(np.sum(distances <= 16.0)),
        "global_peak_within_32px": int(np.sum(distances <= 32.0)),
        "median_global_peak_distance_px": round(float(np.median(distances)), 3),
        "median_gt_neighborhood_to_global_ratio": round(float(np.median(ratios)), 6),
        "median_gt_neighborhood_percentile": round(float(np.median(percentiles)), 6),
        "gt_neighborhood_at_least_half_global": int(np.sum(ratios >= 0.5)),
    }


def evaluate(model_id: str, cases: list[dict]) -> dict:
    config_name, weight_name = MODELS[model_id]
    cfg_model = OmegaConf.load(ROOT / "src" / "configs" / "model" / config_name)
    model = build_model(OmegaConf.create({"model": cfg_model}))
    checkpoint = torch.load(ROOT / "pretrained_weights" / weight_name, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    input_frames = int(cfg_model.frames_in)
    output_frame = int(cfg_model.frames_out) // 2
    rows = []

    with torch.inference_mode():
        for case in cases:
            frame_dir = DATA / "P_EYE_FIRST_PASS_V1" / f"CASE_{case['case']:02d}" / "frames"
            paths = sorted(frame_dir.glob("frame_*.jpg"))
            frames = [cv2.imread(str(path)) for path in paths]
            prepared = [preprocess(frame, int(cfg_model.inp_width), int(cfg_model.inp_height)) for frame in frames]
            for label in case["frames"]:
                index = int(label["frame"])
                window = [
                    prepared[min(max(index + offset, 0), len(frames) - 1)]
                    for offset in range(-(input_frames // 2), input_frames - (input_frames // 2))
                ]
                if bool(cfg_model.rgb_diff):
                    window[0] = torch.abs(window[1] - window[0])
                output = model(torch.cat(window).unsqueeze(0))[0]
                heatmap = torch.sigmoid(output)[0, min(output_frame, output.shape[1] - 1)].cpu().numpy()
                gt_hm = gt_to_heatmap(label["center_xy"], frames[index], heatmap)
                # A 16-pixel image-space neighborhood approximately covers the small
                # blurred ball plus annotation uncertainty; both 16 and 32 pixel
                # global-peak distances are reported, not used for model selection.
                radius_hm = 16.0 * heatmap.shape[1] / max(frames[index].shape[:2])
                yy, xx = np.ogrid[: heatmap.shape[0], : heatmap.shape[1]]
                mask = (xx - gt_hm[0]) ** 2 + (yy - gt_hm[1]) ** 2 <= radius_hm**2
                gt_peak = float(heatmap[mask].max()) if np.any(mask) else 0.0
                global_index = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
                global_hm = np.array([global_index[1], global_index[0]], dtype=np.float32)
                global_xy = heatmap_to_frame(global_hm, frames[index], heatmap)
                distance = float(np.linalg.norm(global_xy - np.asarray(label["center_xy"])))
                rows.append(
                    {
                        "case": int(case["case"]),
                        "frame": index,
                        "release_offset": int(label["release_offset"]),
                        "gt_xy": label["center_xy"],
                        "global_peak_xy": [round(float(v), 3) for v in global_xy],
                        "global_peak_distance_px": round(distance, 3),
                        "global_peak": round(float(heatmap.max()), 8),
                        "gt_neighborhood_peak": round(gt_peak, 8),
                        "gt_neighborhood_to_global_ratio": round(gt_peak / max(float(heatmap.max()), 1e-12), 8),
                        "gt_neighborhood_percentile": round(float(np.mean(heatmap <= gt_peak)), 8),
                    }
                )
    return {"model": model_id, "summary": summarize(rows), "rows": rows}


def main() -> None:
    cases = json.loads(GT_PATH.read_text(encoding="utf-8"))["cases"]
    results = [evaluate(model_id, cases) for model_id in MODEL_IDS]
    payload = {
        "schema_version": "P_EYE_WASB_FAMILY_HEATMAP_SIGNAL_V1",
        "scope": "Burned CLEAN25 failure release through release+5 GT only",
        "purpose": "Decide whether official pretrained heatmaps contain useful signal before any fine-tuning",
        "selection_warning": "Distances and response ratios are diagnostic; no production threshold was tuned",
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({item["model"]: item["summary"] for item in results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    main()
