#!/usr/bin/env python3
"""Pack current product X1 candidates and selected pose into fusion V1 tensors.

This smoke-test adapter has one upstream-selected person slot. It can test ball
candidate ingestion, but cannot validate the network's shooter-selection head.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


PERSON_DIM = 4 + 17 * 3
BALL_DIM = 8
PAIR_DIM = 6
BALL_SOURCES = ("current_general_ball", "release_ball_v2", "rf_detr_medium", "rf_detr_large")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pack(x1_path: Path, pose_path: Path, manifest_path: Path) -> tuple[dict, dict]:
    x1, pose, manifest = load(x1_path), load(pose_path), load(manifest_path)
    digest = manifest["source_video_sha256"]
    if x1["source_video_sha256"] != digest or pose["source_video_sha256"] != digest:
        raise ValueError("X1, pose and video manifest must refer to the same video")
    width, height = manifest["width_px"], manifest["height_px"]
    diagnostics = {int(row["frame_index"]): row["candidates"] for row in x1["diagnostics"]}
    poses = {int(row["frame_index"]): row.get("pose") for row in pose["frames"]}
    frames = list(range(manifest["frame_count"]))
    if set(diagnostics) != set(frames) or set(poses) != set(frames):
        raise ValueError("candidate and pose frames must cover the original clip")
    max_balls = max(1, max(len(rows) for rows in diagnostics.values()))
    time = len(frames)
    # shortcut: this product sidecar retains one selected person; raw person candidates are needed before shooter-head training.
    person = torch.zeros(1, time, 1, PERSON_DIM)
    ball = torch.zeros(1, time, max_balls, BALL_DIM)
    pair = torch.zeros(1, time, 1, max_balls, PAIR_DIM)
    person_mask = torch.zeros(1, time, 1, dtype=torch.bool)
    ball_mask = torch.zeros(1, time, max_balls, dtype=torch.bool)
    candidate_ids = []
    for frame in frames:
        body = poses[frame]
        wrists = None
        if body and len(body.get("keypoints", [])) == 17 and len(body.get("confidence", [])) == 17:
            x1b, y1b, x2b, y2b = body["bbox"]
            values = [(x1b + x2b) / (2 * width), (y1b + y2b) / (2 * height),
                      (x2b - x1b) / width, (y2b - y1b) / height]
            for (x, y), confidence in zip(body["keypoints"], body["confidence"]):
                values.extend((x / width, y / height, confidence))
            person[0, frame, 0] = torch.tensor(values)
            person_mask[0, frame, 0] = True
            wrists = [(body["keypoints"][index], body["confidence"][index]) for index in (9, 10)]
        ids = []
        for index, candidate in enumerate(diagnostics[frame]):
            ids.append(candidate["observation_id"])
            x, y = float(candidate["center_x_px"]), float(candidate["center_y_px"])
            diameter = max(float(candidate["short_side_px"]), 1.0)
            sources = set(candidate.get("sources") or [])
            if sources - set(BALL_SOURCES):
                raise ValueError(f"unknown detector source at frame {frame}: {sources - set(BALL_SOURCES)}")
            values = [x / width, y / height, diameter / min(width, height),
                      float(candidate.get("raw_confidence") or 0.0)]
            values.extend(float(source in sources) for source in BALL_SOURCES)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"non-finite ball feature at frame {frame}")
            ball[0, frame, index] = torch.tensor(values)
            ball_mask[0, frame, index] = True
            if wrists:
                (left, _), (right, _) = wrists
                pair[0, frame, 0, index] = torch.tensor([
                    math.dist(left, (x, y)) / diameter, math.dist(right, (x, y)) / diameter,
                    (x - left[0]) / diameter, (y - left[1]) / diameter,
                    (x - right[0]) / diameter, (y - right[1]) / diameter,
                ])
        candidate_ids.append(ids)
    tensors = {"person": person, "ball": ball, "pair": pair,
               "person_mask": person_mask, "ball_mask": ball_mask,
               "frame_mask": torch.ones(1, time, dtype=torch.bool)}
    metadata = {"source_video_sha256": digest, "frames": time,
                "pose_frames": int(person_mask.sum()), "candidate_rows": int(ball_mask.sum()),
                "max_candidates_per_frame": max_balls, "candidate_ids": candidate_ids}
    return tensors, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_root", type=Path)
    args = parser.parse_args()
    tensors, metadata = pack(args.cache_root / "a2/FIRST_PASS_X1.json",
                             args.cache_root / "P_EYE_PRODUCT_POSE.json",
                             args.cache_root / "benchmark/canonical_manifest.json")
    from research.p_eye_fusion_net_v1 import PEyeFusionNet
    model = PEyeFusionNet(PERSON_DIM, BALL_DIM, PAIR_DIM).eval()
    with torch.no_grad():
        outputs = model(**tensors)
    print(json.dumps({"status": "UNTRAINED_INTERFACE_SMOKE_TEST", "input": {k: v for k, v in metadata.items() if k != "candidate_ids"},
                      "output_shapes": {k: list(v.shape) for k, v in outputs.items()}}, indent=2))


if __name__ == "__main__":
    main()
