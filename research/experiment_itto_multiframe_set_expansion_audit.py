"""Frozen multi-frame Track-On-R candidate-set expansion audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiment_itto_frozen_trackon_verifier import aggregate, sha256
from experiment_itto_reacquisition_certificate import load_pair
from probe_itto_reacquisition_hypothesis_expansion import proposals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackon-root", type=Path, required=True)
    ap.add_argument("--verifier-checkpoint", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repair-path", choices=("splice", "linear8", "lk8"), default="splice")
    ap.add_argument("--proposal-limit", type=int, choices=(5, 20), default=20)
    args = ap.parse_args()

    sys.path.insert(0, str(args.trackon_root))
    from verifier.verifier_predictor import _extract_state_dict, _strip_module_prefix
    from verifier.verifier import Verifier

    config = SimpleNamespace(T=24, verifier_num_layers=6, verifier_embedding_dim=256,
                             verifier_input_size=[384, 512], local_encoder_num_layers=3,
                             query_critic="feature")
    device = torch.device("cuda")
    model = Verifier(config).to(device).eval()
    state = _strip_module_prefix(_extract_state_dict(torch.load(args.verifier_checkpoint, map_location="cpu")))
    model.load_state_dict(state, strict=True)

    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    rows = []
    arrays_cache = {}
    frame_cache = {}
    for event_number, event in enumerate(freeze["selected"], 1):
        video_id, track, final_frame = event["video_id"], event["track"], event["frame"]
        if video_id not in arrays_cache:
            arrays_cache[video_id] = load_pair(args.proxy_root, video_id)
            frame_cache.clear()
        arrays = arrays_cache[video_id]
        frames = []
        for frame in range(final_frame + 1):
            key = (video_id, frame)
            if key not in frame_cache:
                image = cv2.imread(str(args.frames_root / video_id / f"{frame:05d}.jpg"), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(key)
                frame_cache[key] = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
            frames.append(frame_cache[key])
        query_xy = arrays["human"][track, 0]
        gt = arrays["human"][track, final_frame]
        cot_track = arrays["cotracker"][track, :final_frame + 1].copy()
        tap_track = arrays["tapir"][track, :final_frame + 1].copy()
        mean_track = (cot_track + tap_track) / 2.0
        cot_track[0] = tap_track[0] = mean_track[0] = query_xy
        props = proposals(frames[0], frames[-1], query_xy)
        gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames] if args.repair_path == "lk8" else None
        candidate_tracks = [cot_track, tap_track, mean_track]
        sources = ["cotracker", "tapir", "mean"]
        for proposal in props[:args.proposal_limit]:
            repaired = mean_track.copy()
            if args.repair_path == "linear8":
                start = max(0, final_frame - 8)
                for frame in range(start + 1, final_frame + 1):
                    alpha = (frame - start) / (final_frame - start)
                    repaired[frame] = (1 - alpha) * mean_track[start] + alpha * proposal["xy"]
            elif args.repair_path == "lk8":
                start = max(0, final_frame - 8)
                backward = np.zeros((final_frame - start + 1, 2), dtype=np.float32)
                backward[-1] = proposal["xy"]
                for frame in range(final_frame, start, -1):
                    previous, status, _ = cv2.calcOpticalFlowPyrLK(
                        gray[frame], gray[frame - 1], backward[frame - start].reshape(1, 1, 2),
                        None, winSize=(15, 15), maxLevel=2)
                    backward[frame - start - 1] = (
                        previous.reshape(2) if previous is not None and bool(status.item())
                        else backward[frame - start])
                offset = backward[0] - mean_track[start]
                for frame in range(start + 1, final_frame + 1):
                    alpha = (frame - start) / (final_frame - start)
                    repaired[frame] = backward[frame - start] - (1 - alpha) * offset
            else:
                repaired[-1] = proposal["xy"]
            candidate_tracks.append(repaired)
            sources.append("proposal")
        tracks_np = np.stack(candidate_tracks, axis=1).astype(np.float32)  # T,M,2
        tracks = torch.from_numpy(tracks_np[:, None][None]).to(device)     # 1,T,1,M,2
        query = torch.tensor([[[0.0, float(query_xy[0]), float(query_xy[1])]]], device=device)
        rgb = np.stack([frame[:, :, ::-1] for frame in frames])
        video = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float()[None].to(device)
        with torch.inference_mode():
            teacher_logits = model.efficient_forward(video, tracks[..., :3, :], query,
                                                       max_frames_per_pass=8)[0, -1, 0]
            expanded_logits = model.efficient_forward(video, tracks, query,
                                                        max_frames_per_pass=8)[0, -1, 0]
        teacher_prob = teacher_logits.softmax(-1)
        expanded_prob = expanded_logits.softmax(-1)
        teacher_index = int(teacher_logits.argmax())
        expanded_index = int(expanded_logits.argmax())
        endpoints = tracks_np[-1]
        errors = np.linalg.norm(endpoints - gt[None], axis=1)
        rows.append({
            "video": video_id, "track": track, "frame": final_frame, "gap": event["gap"],
            "stratum": event["stratum"], "cotracker": float(errors[0]), "tapir": float(errors[1]),
            "teacher_disagreement": float(np.linalg.norm(cot_track[-1] - tap_track[-1])),
            "cotracker_visible": bool(arrays["cotracker_visible"][track, final_frame]),
            "tapir_visible": bool(arrays["tapir_visible"][track, final_frame]),
            "mean": float(errors[2]), "teacher_oracle": float(errors[:2].min()),
            "proposal_top1": float(errors[3]), "expanded_oracle": float(errors.min()),
            "frozen_verifier_teacher_only": float(errors[teacher_index]),
            "frozen_verifier": float(errors[expanded_index]),
            "selected_source": sources[expanded_index],
            "teacher_only_selected_source": sources[teacher_index],
            "softmax_max": float(expanded_prob.max().cpu()),
            "softmax_entropy": float(-(expanded_prob * expanded_prob.clamp_min(1e-12).log()).sum().cpu()),
            "teacher_only_softmax_max": float(teacher_prob.max().cpu()),
            "teacher_only_softmax_entropy": float(
                -(teacher_prob * teacher_prob.clamp_min(1e-12).log()).sum().cpu()),
            "both_teachers_failed_gt16": event["stratum"] == "both_teachers_failed_gt16",
            # Not part of this frozen audit; supplied only so shared aggregate has a complete key.
            "frozen_verifier_independent": float(errors[expanded_index]),
            "independent_selected_source": sources[expanded_index],
        })
        del video, tracks, teacher_logits, expanded_logits
        torch.cuda.empty_cache()
        print(f"{event_number}/{len(freeze['selected'])} {video_id} {track}:{final_frame}", flush=True)

    failed = [r for r in rows if r["both_teachers_failed_gt16"]]
    success = [r for r in rows if not r["both_teachers_failed_gt16"]]
    result = {
        "status": "M8_CANDIDATE_COUNT_CONTROL_ALREADY_OBSERVED_VIDEOS" if args.proposal_limit == 5 else ("FROZEN_MULTIFRAME_EXPLORATORY_ALREADY_OBSERVED_VIDEOS" if args.repair_path == "splice" else "LINEAR8_REPAIR_CONSTRUCTION_CONTROL_ALREADY_OBSERVED_VIDEOS" if args.repair_path == "linear8" else "LK8_REPAIR_CONSTRUCTION_CONTROL_ALREADY_OBSERVED_VIDEOS"),
        "freeze_sha256": sha256(args.freeze),
        "verifier_checkpoint_sha256": sha256(args.verifier_checkpoint),
        "all": aggregate(rows), "both_teachers_failed_gt16": aggregate(failed),
        "at_least_one_teacher_success_le16": aggregate(success),
        "event_rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
