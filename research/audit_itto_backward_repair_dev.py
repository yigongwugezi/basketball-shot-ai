"""Development audit of full image-tracked repair trajectories; no model fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from experiment_itto_reacquisition_certificate import extract_events, load_pair
from probe_itto_reacquisition_hypothesis_expansion import proposals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--cotracker-root", type=Path, required=True)
    ap.add_argument("--tapir-root", type=Path)
    ap.add_argument("--tracker", choices=("cotracker", "tapir"), default="cotracker")
    ap.add_argument("--proposal-limit", type=int, choices=(5, 20), default=5)
    ap.add_argument("--event-selection", type=Path)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    import sys
    if args.tracker == "cotracker":
        sys.path.insert(0, str(args.cotracker_root))
        from cotracker.models.build_cotracker import build_cotracker
        from cotracker.models.evaluation_predictor import EvaluationPredictor
        model = build_cotracker(checkpoint=str(args.checkpoint), offline=True, v2=False, window_len=60).cuda().eval()
        predictor = EvaluationPredictor(model, grid_size=0, local_grid_size=0, sift_size=0,
                                        single_point=0, num_uniformly_sampled_pts=0, n_iters=6,
                                        local_extent=50, interp_shape=(384, 512))
    else:
        if args.tapir_root is None:
            ap.error("--tapir-root is required for TAPIR")
        sys.path.insert(0, str(args.tapir_root))
        from tapnet.torch.tapir_model import TAPIR
        model = TAPIR(pyramid_level=0, extra_convs=False)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        model = model.cuda().eval()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["train"]
    selected_keys = None
    if args.event_selection:
        selected_keys = {(r["video"], r["track"], r["frame"])
                         for r in json.loads(args.event_selection.read_text(encoding="utf-8"))["selected"]}
    rows = []
    for video_row in selection:
        video_id = video_row["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        events = extract_events(video_id, arrays)
        strata = {
            "all_wrong": [e for e in events if min(e["errors"]["cotracker"], e["errors"]["tapir"]) > 16],
            "at_least_one_right": [e for e in events if min(e["errors"]["cotracker"], e["errors"]["tapir"]) <= 16],
        }
        selected = []
        for stratum, candidates in strata.items():
            if selected_keys is None:
                candidates.sort(key=lambda e: hashlib.sha256(
                    f"itto-backward-track-dev-v1|{video_id}|{e['track']}|{e['frame']}".encode()).digest())
                selected.extend((stratum, e) for e in candidates[:2])
            else:
                selected.extend((stratum, e) for e in candidates
                                if (video_id, e["track"], e["frame"]) in selected_keys)
        for stratum, event in selected:
            track, last = event["track"], event["frame"]
            frames = []
            for frame in range(last + 1):
                image = cv2.imread(str(args.frames_root / video_id / f"{frame:05d}.jpg"))
                if image is None:
                    raise FileNotFoundError((video_id, frame))
                frames.append(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA))
            query = arrays["human"][track, 0]
            gt = arrays["human"][track, last]
            props = proposals(frames[0], frames[-1], query)[:args.proposal_limit]
            if not props:
                continue
            rgb_reverse = np.stack([frame[..., ::-1] for frame in frames[::-1]]).copy()
            queries = np.asarray([[0, *p["xy"]] for p in props], dtype=np.float32)
            if args.tracker == "cotracker":
                video = torch.from_numpy(rgb_reverse).permute(0, 3, 1, 2).float()[None].cuda()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tracks, vis = predictor(video, torch.from_numpy(queries)[None].cuda())
                backward = tracks[0, :, :len(props)].permute(1, 0, 2).float().cpu().numpy()
            else:
                import torch.nn.functional as F
                video = torch.from_numpy(rgb_reverse).permute(0, 3, 1, 2).float()
                video = F.interpolate(video, size=(255, 255), mode="bilinear", align_corners=False)
                video = (video / 255.0 * 2.0 - 1.0).permute(0, 2, 3, 1)[None].cuda()
                tapir_queries = np.stack([queries[:, 0], queries[:, 2], queries[:, 1]], axis=1)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(video, torch.from_numpy(tapir_queries)[None].cuda())
                backward = outputs["tracks"][0].float().cpu().numpy()
            closure = np.linalg.norm(backward[:, -1] - query, axis=1)
            endpoint_error = np.linalg.norm(np.asarray([p["xy"] for p in props]) - gt, axis=1)
            before_gap = max(0, last - event["gap"] - 1)
            before_error = np.linalg.norm(backward[:, last - before_gap] - arrays["human"][track, before_gap], axis=1)
            rows.append({
                "video": video_id, "track": track, "frame": last, "gap": event["gap"],
                "stratum": stratum, "teacher_best": min(event["errors"]["cotracker"], event["errors"]["tapir"]),
                "endpoint_errors": endpoint_error.tolist(), "query_closure_errors": closure.tolist(),
                "pre_occlusion_errors": before_error.tolist(),
                "proposal_oracle_endpoint_le16": bool(np.any(endpoint_error <= 16)),
                "joint_endpoint_and_query_le16": bool(np.any((endpoint_error <= 16) & (closure <= 16))),
                "joint_endpoint_and_pre_occlusion_le16": bool(np.any((endpoint_error <= 16) & (before_error <= 16))),
            })
            print(f"{len(rows)} {video_id} {track}:{last} {stratum}", flush=True)
            del video
            torch.cuda.empty_cache()
    result = {"protocol": "ITTO_BACKWARD_TRACK_DEV_V1", "tracker": args.tracker,
              "proposal_limit": args.proposal_limit, "rows": rows}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
