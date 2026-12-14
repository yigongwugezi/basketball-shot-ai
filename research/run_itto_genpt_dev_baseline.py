"""Official GenPT sliding-window inference on public ITTO-MOSE development videos."""

import argparse
import json
import sys
import typing
from pathlib import Path

import cv2
import hydra
import numpy as np
import torch
import typing_extensions
from omegaconf import OmegaConf

from experiment_itto_reacquisition_certificate import extract_events, load_pair


def track(model, frames, query_xy, num_samples):
    device = next(model.parameters()).device
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device)
    t_total, n = video.shape[1], query_xy.shape[0]
    query = torch.from_numpy(query_xy).to(device).float()
    queries = torch.cat((query[None], torch.zeros(1, n, 1, device=device)), dim=-1)
    output_xy = torch.zeros(1, t_total, n, 2, device=device)
    output_vis = torch.zeros(1, t_total, n, device=device)
    output_conf = torch.zeros(1, t_total, n, device=device)
    first_features = model.tracker.get_fmaps_pyramid(video[:, :1])
    query_features = model.tracker.get_query_feats(first_features, queries)
    query_features = [[feature.expand(num_samples, -1, -1, -1, -1)
                       for feature in level] for level in query_features]
    previous = (None, None, None)
    cur, end, window = 0, min(16, t_total), min(16, t_total)
    while True:
        old_end = end
        end = cur + window
        if end > t_total:
            difference = end - t_total
            end -= difference
            cur = max(cur - difference, 0)
        overlap = old_end - cur if cur > 0 else 1
        window_video = video[:, cur:end]
        fmaps = model.tracker.get_fmaps_pyramid(window_video)
        fmaps = [feature.expand(num_samples, -1, -1, -1, -1) for feature in fmaps]
        sample, _ = model(
            video=window_video.expand(num_samples, -1, -1, -1, -1),
            queries=queries.expand(num_samples, -1, -1),
            t=torch.ones(num_samples, end - cur, n, 1, device=device),
            query_feats_pyramid=query_features, fmaps_pyramid=fmaps,
            prev_trajs_coords=previous[0], prev_vis=previous[1], prev_conf=previous[2],
            curr_frame_range=(cur, end), frame_overlap=overlap,
            num_refinement_steps=3, return_all=True,
        )
        coords, visibility, confidence = sample
        if num_samples > 1:
            best = confidence[:, -1, :, :, 0].sigmoid().mean(dim=1).argmax(dim=0)
            coords = torch.gather(coords, 0, best[None, None, None, :, None].expand(1, coords.shape[1], end-cur, n, 2))
            visibility = torch.gather(visibility, 0, best[None, None, None, :, None].expand(1, visibility.shape[1], end-cur, n, 1))
            confidence = torch.gather(confidence, 0, best[None, None, None, :, None].expand(1, confidence.shape[1], end-cur, n, 1))
        previous = tuple(value[:, -1].expand(num_samples, -1, -1, -1) for value in (coords, visibility, confidence))
        output_xy[:, cur:end] = previous[0][:1]
        output_vis[:, cur:end] = previous[1][:1, ..., 0].sigmoid()
        output_conf[:, cur:end] = previous[2][:1, ..., 0].sigmoid()
        if end >= t_total:
            break
        cur += window // 2
    return (output_xy[0].cpu().numpy().transpose(1, 0, 2),
            output_vis[0].cpu().numpy().T, output_conf[0].cpu().numpy().T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--genpt-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--proxy-root", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--tracks-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--num-samples", type=int, choices=(1, 5), default=1)
    args = parser.parse_args()
    typing.Self = typing_extensions.Self  # Python 3.10 compatibility; official source expects 3.11.
    sys.path.insert(0, str(args.genpt_root))
    config = OmegaConf.load(args.genpt_root / "configs/model/genpt_fm.yaml")
    config.seed = 42
    model = hydra.utils.instantiate(config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    selection = json.loads(args.selection.read_text())["selected"]["train"]
    if args.limit_videos:
        selection = [x for x in selection if x["video_id"] == "002b4dce"][: args.limit_videos]
    args.tracks_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in selection:
        video_id = item["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        length = min(arrays["human"].shape[1], args.max_frames or 10**9)
        frames = []
        for t in range(length):
            frame = cv2.imread(str(args.frames_root / video_id / f"{t:05d}.jpg"))
            if frame is None:
                raise FileNotFoundError((video_id, t))
            frames.append(cv2.cvtColor(cv2.resize(frame, (512, 384)), cv2.COLOR_BGR2RGB))
        query = arrays["human"][:, 0].astype(np.float32) * [2.0, 1.5]
        with torch.inference_mode():
            coords, visible, confidence = track(model, np.stack(frames), query, args.num_samples)
        coords /= [2.0, 1.5]
        out = args.tracks_dir / f"{video_id}_genpt{args.num_samples}.npz"
        np.savez_compressed(out, tracks_xy_256=coords, visibility_score=visible,
                            confidence_score=confidence, video_id=video_id)
        if args.max_frames:
            print("PILOT", video_id, coords.shape, float(np.max(np.abs(coords[:, 0] - arrays["human"][:, 0]))), flush=True)
            continue
        for event in extract_events(video_id, arrays):
            k, t = event["track"], event["frame"]
            rows.append({"video": video_id, "track": k, "frame": t, "gap": event["gap"],
                         "teacher_best": min(event["errors"]["cotracker"], event["errors"]["tapir"]),
                         "genpt": float(np.linalg.norm(coords[k, t] - arrays["human"][k, t])),
                         "genpt_visible": float(visible[k, t]),
                         "genpt_confidence": float(confidence[k, t])})
        print("DONE", video_id, coords.shape, sum(row["video"] == video_id for row in rows), flush=True)
        args.output.write_text(json.dumps({"protocol": f"ITTO_GENPT_OFFICIAL_BEST_OF_{args.num_samples}_PUBLIC_DEV_V1",
                                          "checkpoint": str(args.checkpoint), "events": rows}, indent=2))


if __name__ == "__main__":
    main()
