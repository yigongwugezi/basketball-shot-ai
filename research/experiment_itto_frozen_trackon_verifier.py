"""Score teacher-external reacquisition candidates with frozen Track-On-R verifier.

Each event is represented as a two-frame correspondence problem: the original
task query frame and the first human-visible frame after an occlusion. Every
candidate trajectory starts at the provided query and ends at either a teacher
prediction, their mean, or one of 20 label-free NCC proposals. GT is used only
after the frozen verifier selects a candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiment_itto_reacquisition_certificate import extract_events, load_pair
from probe_itto_reacquisition_hypothesis_expansion import proposals


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {"events": 0}
    methods = ("cotracker", "tapir", "mean", "teacher_oracle", "proposal_top1",
               "expanded_oracle", "frozen_verifier_teacher_only", "frozen_verifier",
               "frozen_verifier_independent")
    out = {}
    for method in methods:
        values = np.asarray([r[method] for r in rows])
        per_video = {}
        for video in sorted({r["video"] for r in rows}):
            v = np.asarray([r[method] for r in rows if r["video"] == video])
            per_video[video] = {"events": len(v), "mean_error": float(v.mean()),
                                "success_le16": float(np.mean(v <= 16))}
        out[method] = {
            "mean_error": float(values.mean()), "median_error": float(np.median(values)),
            "success_le16": float(np.mean(values <= 16)),
            "video_macro_mean_error": float(np.mean([v["mean_error"] for v in per_video.values()])),
            "video_macro_success_le16": float(np.mean([v["success_le16"] for v in per_video.values()])),
            "per_video": per_video,
        }
    selected_sources = defaultdict(int)
    for row in rows:
        selected_sources[row["selected_source"]] += 1
    out["frozen_verifier"]["selected_source_counts"] = dict(selected_sources)
    out["frozen_verifier"]["mean_softmax_max"] = float(np.mean([r["softmax_max"] for r in rows]))
    out["frozen_verifier"]["mean_softmax_entropy"] = float(np.mean([r["softmax_entropy"] for r in rows]))
    teacher_sources = defaultdict(int)
    for row in rows:
        teacher_sources[row["teacher_only_selected_source"]] += 1
    out["frozen_verifier_teacher_only"]["selected_source_counts"] = dict(teacher_sources)
    out["frozen_verifier_teacher_only"]["mean_softmax_max"] = float(
        np.mean([r["teacher_only_softmax_max"] for r in rows]))
    out["frozen_verifier_teacher_only"]["mean_softmax_entropy"] = float(
        np.mean([r["teacher_only_softmax_entropy"] for r in rows]))
    independent_sources = defaultdict(int)
    for row in rows:
        independent_sources[row["independent_selected_source"]] += 1
    out["frozen_verifier_independent"]["selected_source_counts"] = dict(independent_sources)
    return {"events": len(rows), "methods": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackon-root", type=Path, required=True)
    ap.add_argument("--verifier-checkpoint", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=("train", "test"))
    ap.add_argument("--max-events", type=int)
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

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows = []
    done = False
    for item in selection["selected"][args.split]:
        video_id = item["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        events = extract_events(video_id, arrays)
        frame0_bgr = cv2.resize(cv2.imread(str(args.frames_root / video_id / "00000.jpg")),
                                (256, 256), interpolation=cv2.INTER_AREA)
        for event in events:
            if args.max_events is not None and len(rows) >= args.max_events:
                done = True
                break
            frame = event["frame"]
            target_bgr = cv2.resize(cv2.imread(str(args.frames_root / video_id / f"{frame:05d}.jpg")),
                                    (256, 256), interpolation=cv2.INTER_AREA)
            track = event["track"]
            query_xy = arrays["human"][track, 0]
            gt = arrays["human"][track, frame]
            cot = arrays["cotracker"][track, frame]
            tap = arrays["tapir"][track, frame]
            mean = (cot + tap) / 2.0
            props = proposals(frame0_bgr, target_bgr, query_xy)
            candidates = [
                {"source": "cotracker", "xy": cot},
                {"source": "tapir", "xy": tap},
                {"source": "mean", "xy": mean},
                *[{"source": "proposal", "xy": p["xy"]} for p in props],
            ]
            endpoints = np.asarray([c["xy"] for c in candidates], np.float32)
            starts = np.repeat(query_xy[None].astype(np.float32), len(candidates), axis=0)
            tracks = torch.from_numpy(np.stack([starts, endpoints], axis=0)[None, :, None]).to(device)
            query = torch.tensor([[[0.0, float(query_xy[0]), float(query_xy[1])]]], device=device)
            rgb = np.stack([frame0_bgr[:, :, ::-1], target_bgr[:, :, ::-1]])
            video = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float()[None].to(device)
            with torch.inference_mode():
                logits = model.efficient_forward(video, tracks, query)[0, 1, 0]
                probabilities = logits.softmax(-1)
                teacher_logits = model.efficient_forward(video, tracks[..., :3, :], query)[0, 1, 0]
                teacher_probabilities = teacher_logits.softmax(-1)
                independent_logits = model.efficient_forward(
                    video, tracks.transpose(2, 3), query.expand(1, len(candidates), 3)
                )[0, 1, :, 0]
            index = int(logits.argmax())
            teacher_index = int(teacher_logits.argmax())
            independent_index = int(independent_logits.argmax())
            errors = np.linalg.norm(endpoints - gt[None], axis=1)
            entropy = float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum().cpu())
            rows.append({
                "video": video_id, "track": track, "frame": frame, "gap": event["gap"],
                "cotracker": float(errors[0]), "tapir": float(errors[1]), "mean": float(errors[2]),
                "teacher_oracle": float(errors[:2].min()), "proposal_top1": float(errors[3]),
                "expanded_oracle": float(errors.min()), "frozen_verifier": float(errors[index]),
                "frozen_verifier_teacher_only": float(errors[teacher_index]),
                "frozen_verifier_independent": float(errors[independent_index]),
                "selected_index": index, "selected_source": candidates[index]["source"],
                "softmax_max": float(probabilities.max().cpu()), "softmax_entropy": entropy,
                "teacher_only_selected_source": candidates[teacher_index]["source"],
                "teacher_only_softmax_max": float(teacher_probabilities.max().cpu()),
                "teacher_only_softmax_entropy": float(
                    -(teacher_probabilities * teacher_probabilities.clamp_min(1e-12).log()).sum().cpu()),
                "independent_selected_source": candidates[independent_index]["source"],
                "both_teachers_failed_gt16": bool(errors[0] > 16 and errors[1] > 16),
            })
            if len(rows) % 25 == 0:
                print("events", len(rows), "last", video_id, frame, flush=True)
        if done:
            break

    failed = [r for r in rows if r["both_teachers_failed_gt16"]]
    result = {
        "status": "FROZEN_EXTERNAL_MODEL_EXPLORATORY_ON_ALREADY_OBSERVED_SPLIT",
        "protocol": "Two-frame query-to-reappearance scoring; frozen official Track-On-R verifier; pure-PyTorch MMCV-2.2-equivalent deformable attention; GT post-selection only",
        "trackon_commit": "04efe8a137bd76e45e07382f02748794c9b61a96",
        "verifier_checkpoint_sha256": sha256(args.verifier_checkpoint),
        "split": args.split, "max_events": args.max_events,
        "all": aggregate(rows), "both_teachers_failed_gt16": aggregate(failed),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
