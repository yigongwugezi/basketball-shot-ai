"""Measure the last-frame discontinuity in frozen repair candidates."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from experiment_itto_reacquisition_certificate import load_pair
from probe_itto_reacquisition_hypothesis_expansion import proposals


def summary(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "gt16_fraction": float(np.mean(values > 16))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--proxy-root", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze_bytes = args.freeze.read_bytes()
    events = json.loads(freeze_bytes)["selected"]
    cache = {}
    rows = []
    for event in events:
        video, track, frame = event["video_id"], event["track"], event["frame"]
        if video not in cache:
            cache[video] = load_pair(args.proxy_root, video)
        data = cache[video]
        query = data["human"][track, 0]
        gt = data["human"][track, frame]
        read = lambda index: cv2.resize(cv2.imread(str(args.frames_root / video / f"{index:05d}.jpg")), (256, 256), interpolation=cv2.INTER_AREA)
        found = proposals(read(0), read(frame), query)
        mean = (data["cotracker"][track] + data["tapir"][track]) / 2
        prev = mean[frame - 1]
        distances = [float(np.linalg.norm(p["xy"] - gt)) for p in found]
        jumps = [float(np.linalg.norm(p["xy"] - prev)) for p in found]
        teacher_jumps = [float(np.linalg.norm(data[name][track, frame] - data[name][track, frame - 1]))
                         for name in ("cotracker", "tapir")]
        rows.append({"video": video, "track": track, "frame": frame,
                     "all_wrong": event["stratum"] == "both_teachers_failed_gt16",
                     "proposal_min_error": min(distances),
                     "proposal_top1_jump": jumps[0],
                     "proposal_best_jump": jumps[int(np.argmin(distances))],
                     "teacher_max_jump": max(teacher_jumps),
                     "proposal_median_jump": float(np.median(jumps))})
    recovered = [r for r in rows if r["all_wrong"] and r["proposal_min_error"] <= 16]
    result = {"status": "EXPLORATORY_CANDIDATE_CONSTRUCTION_AUDIT",
              "freeze_sha256": hashlib.sha256(freeze_bytes).hexdigest(),
              "events": len(rows), "recoverable_all_wrong": len(recovered),
              "all_events": {key: summary([r[key] for r in rows]) for key in
                             ("proposal_top1_jump", "proposal_best_jump", "proposal_median_jump", "teacher_max_jump")},
              "recoverable_all_wrong_events": {key: summary([r[key] for r in recovered]) for key in
                                               ("proposal_top1_jump", "proposal_best_jump", "proposal_median_jump", "teacher_max_jump")}}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
