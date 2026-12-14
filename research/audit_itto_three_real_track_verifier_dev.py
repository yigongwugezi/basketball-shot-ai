"""Frozen Track-On-R scoring of three genuine public tracker trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiment_itto_reacquisition_certificate import extract_events, load_pair


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackon-root", type=Path, required=True)
    ap.add_argument("--verifier-checkpoint", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--tapnextpp-tracks", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--duplicate-candidates", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.trackon_root))
    from verifier.verifier_predictor import _extract_state_dict, _strip_module_prefix
    from verifier.verifier import Verifier

    config = SimpleNamespace(T=24, verifier_num_layers=6, verifier_embedding_dim=256,
                             verifier_input_size=[384, 512], local_encoder_num_layers=3,
                             query_critic="feature")
    model = Verifier(config).cuda().eval()
    state = _strip_module_prefix(_extract_state_dict(torch.load(args.verifier_checkpoint, map_location="cpu")))
    model.load_state_dict(state, strict=True)
    names = ("cotracker", "tapir", "tapnextpp")
    rows = []
    selected_videos = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["train"]
    for video_row in selected_videos:
        video_id = video_row["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        tapnextpp = np.load(args.tapnextpp_tracks / f"{video_id}_tapnextpp.npz")["tracks_xy_256"]
        if tapnextpp.shape != arrays["human"].shape:
            raise RuntimeError(f"TAPNext++ track shape mismatch: {video_id}")
        events = extract_events(video_id, arrays)
        for all_wrong in (True, False):
            candidates = [e for e in events if
                          (min(e["errors"]["cotracker"], e["errors"]["tapir"]) > 16) == all_wrong]
            candidates.sort(key=lambda e: hashlib.sha256(
                f"itto-backward-track-dev-v1|{video_id}|{e['track']}|{e['frame']}".encode()).digest())
            for event in candidates[:2]:
                k, last = event["track"], event["frame"]
                query = arrays["human"][k, 0]
                paths = [arrays["cotracker"][k, :last + 1].copy(),
                         arrays["tapir"][k, :last + 1].copy(),
                         tapnextpp[k, :last + 1].copy()]
                for path in paths:
                    path[0] = query
                candidate_names = names
                if args.duplicate_candidates:
                    paths = paths + [p.copy() for p in paths]
                    candidate_names = names + tuple(f"{name}_copy" for name in names)
                tracks = torch.from_numpy(np.stack(paths, axis=1).astype(np.float32)[:, None][None]).cuda()
                frames = []
                for t in range(last + 1):
                    image = cv2.imread(str(args.frames_root / video_id / f"{t:05d}.jpg"))
                    if image is None:
                        raise FileNotFoundError((video_id, t))
                    frames.append(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)[..., ::-1])
                video = torch.from_numpy(np.stack(frames).copy()).permute(0, 3, 1, 2).float()[None].cuda()
                q = torch.tensor([[[0.0, float(query[0]), float(query[1])]]], device="cuda")
                with torch.inference_mode():
                    logits = model.efficient_forward(video, tracks, q, max_frames_per_pass=8)[0, -1, 0]
                scores = logits.float().cpu().numpy()
                gt = arrays["human"][k, last]
                errors = np.linalg.norm(np.asarray([p[-1] for p in paths]) - gt[None], axis=1)
                choice = int(np.argmax(scores))
                rows.append({
                    "video": video_id, "track": k, "frame": last, "gap": event["gap"],
                    "old_teachers_all_wrong": all_wrong,
                    "errors": {name: float(value) for name, value in zip(candidate_names, errors)},
                    "logits": {name: float(value) for name, value in zip(candidate_names, scores)},
                    "selected": candidate_names[choice], "selected_error": float(errors[choice]),
                    "oracle_error": float(errors.min()),
                })
                print(len(rows), video_id, k, last, rows[-1]["selected"], flush=True)
                del video, tracks, logits
                torch.cuda.empty_cache()
    args.output.write_text(json.dumps({
        "protocol": "ITTO_THREE_REAL_TRACK_VERIFIER_DEV_V1",
        "duplicate_candidates": args.duplicate_candidates, "rows": rows,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
