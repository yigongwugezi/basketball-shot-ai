"""Run frozen CoTracker3 or TAPIR proxies on a frozen ITTO-MOSE selection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_human(annotation_root: Path, video_id: str):
    arrays = [
        np.load(annotation_root / video_id / f"{video_id}_{kind}.npy")
        for kind in ("gradient", "random")
    ]
    data = np.concatenate(arrays, axis=0).astype(np.float32)
    return data[..., :2], data[..., 2].astype(bool)


def load_video(frame_root: Path, video_id: str):
    paths = sorted((frame_root / video_id).glob("*.jpg"), key=lambda path: int(path.stem))
    frames = [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in paths]
    if not frames:
        raise RuntimeError(f"no frames: {video_id}")
    return np.stack(frames)


def run_cotracker(video: np.ndarray, queries_xy: np.ndarray, checkpoint: Path):
    from cotracker.models.build_cotracker import build_cotracker
    from cotracker.models.evaluation_predictor import EvaluationPredictor

    device = torch.device("cuda")
    model = build_cotracker(
        checkpoint=str(checkpoint), offline=True, v2=False, window_len=60
    ).to(device).eval()
    predictor = EvaluationPredictor(
        model,
        grid_size=0,
        local_grid_size=0,
        sift_size=0,
        single_point=0,
        num_uniformly_sampled_pts=0,
        n_iters=6,
        local_extent=50,
        interp_shape=(384, 512),
    )
    video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).float()[None].to(device)
    queries = np.concatenate(
        [np.zeros((len(queries_xy), 1), np.float32), queries_xy.astype(np.float32)], axis=1
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        tracks, visibility = predictor(video_tensor, torch.from_numpy(queries)[None].to(device))
    tracks = tracks[0, :, : len(queries_xy)].permute(1, 0, 2).cpu().numpy()
    visibility = visibility[0, :, : len(queries_xy)].permute(1, 0).cpu().numpy() > 0.6
    del model, predictor, video_tensor
    torch.cuda.empty_cache()
    return tracks, visibility


def run_cotracker_online(video: np.ndarray, queries_xy: np.ndarray, checkpoint: Path):
    from cotracker.predictor import CoTrackerOnlinePredictor

    device = torch.device("cuda")
    predictor = CoTrackerOnlinePredictor(
        checkpoint=str(checkpoint), offline=False, v2=False, window_len=16
    ).to(device).eval()
    video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).float()[None].to(device)
    queries = np.concatenate(
        [np.zeros((len(queries_xy), 1), np.float32), queries_xy.astype(np.float32)], axis=1
    )
    queries_tensor = torch.from_numpy(queries)[None].to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor(
            video_chunk=video_tensor,
            is_first_step=True,
            queries=queries_tensor,
            add_support_grid=False,
        )
        tracks = visibility = None
        for start in range(0, video_tensor.shape[1] - predictor.step, predictor.step):
            tracks, visibility = predictor(
                video_chunk=video_tensor[:, start : start + predictor.step * 2],
                add_support_grid=False,
                grid_size=0,
            )
    if tracks is None or visibility is None:
        raise RuntimeError("online tracker produced no output")
    tracks = tracks[0, :, : len(queries_xy)].permute(1, 0, 2).float().cpu().numpy()
    visibility = visibility[0, :, : len(queries_xy)].permute(1, 0).cpu().numpy()
    del predictor, video_tensor, queries_tensor
    torch.cuda.empty_cache()
    return tracks, visibility


def run_tapir(video: np.ndarray, queries_xy: np.ndarray, checkpoint: Path):
    from tapnet.torch.tapir_model import TAPIR

    device = torch.device("cuda")
    model = TAPIR(pyramid_level=0, extra_convs=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = model.to(device).eval()
    height, width = video.shape[1:3]
    # Resize on CPU so high-resolution source frames do not temporarily occupy
    # several GB of GPU memory before TAPIR's fixed 255x255 input is formed.
    frames = torch.from_numpy(video).permute(0, 3, 1, 2).float()
    frames = F.interpolate(frames, size=(255, 255), mode="bilinear", align_corners=False)
    frames = (frames / 255.0 * 2.0 - 1.0).permute(0, 2, 3, 1).to(device)
    scaled = queries_xy.astype(np.float32).copy()
    scaled[:, 0] *= 255 / (width - 1)
    scaled[:, 1] *= 255 / (height - 1)
    # TAPIR query order is time, y, x.
    queries = np.stack([np.zeros(len(scaled)), scaled[:, 1], scaled[:, 0]], axis=1).astype(np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(frames[None], torch.from_numpy(queries)[None].to(device))
    tracks = outputs["tracks"][0].cpu().numpy()
    occlusion = outputs["occlusion"][0]
    expected = outputs["expected_dist"][0]
    visibility = (((1 - torch.sigmoid(occlusion)) * (1 - torch.sigmoid(expected))) > 0.5).cpu().numpy()
    del model, frames
    torch.cuda.empty_cache()
    return tracks, visibility


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracker", choices=("cotracker", "cotracker_online", "tapir"), required=True
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotation_root = args.data_root / "mose" / "annotations"
    frame_root = args.data_root / "mose" / "frames"

    for split, rows in selection["selected"].items():
        for row in rows:
            video_id = row["video_id"]
            output = args.output_dir / f"{video_id}_{args.tracker}.npz"
            if output.exists():
                saved = np.load(output)
                if saved["tracks_xy_256"].shape[:2] == (row["foreground_tracks"], row["frames"]):
                    print(f"skip {split} {video_id}", flush=True)
                    continue
            actual_frames = len(list((frame_root / video_id).glob("*.jpg")))
            if actual_frames != row["frames"]:
                print(f"defer {split} {video_id}: {actual_frames}/{row['frames']}", flush=True)
                continue
            human_xy, human_visible = load_human(annotation_root, video_id)
            video = load_video(frame_root, video_id)
            height, width = video.shape[1:3]
            if human_xy.shape[:2] != (row["foreground_tracks"], row["frames"]):
                raise RuntimeError(f"human shape mismatch: {video_id} {human_xy.shape}")
            query_xy = human_xy[:, 0]
            print(f"run {split} {video_id} {args.tracker}", flush=True)
            if args.tracker == "cotracker":
                tracks, visible = run_cotracker(video, query_xy, args.checkpoint)
                tracks[..., 0] *= 255 / (width - 1)
                tracks[..., 1] *= 255 / (height - 1)
            elif args.tracker == "cotracker_online":
                tracks, visible = run_cotracker_online(video, query_xy, args.checkpoint)
                tracks[..., 0] *= 255 / (width - 1)
                tracks[..., 1] *= 255 / (height - 1)
            else:
                tracks, visible = run_tapir(video, query_xy, args.checkpoint)
            human_256 = human_xy.copy()
            human_256[..., 0] *= 255 / (width - 1)
            human_256[..., 1] *= 255 / (height - 1)
            np.savez_compressed(
                output,
                tracks_xy_256=tracks.astype(np.float32),
                visible=visible.astype(bool),
                human_xy_256=human_256.astype(np.float32),
                human_visible=human_visible.astype(bool),
                video_id=video_id,
                tracker=args.tracker,
                width=width,
                height=height,
            )
            print(f"done {split} {video_id} {tracks.shape}", flush=True)


if __name__ == "__main__":
    main()
