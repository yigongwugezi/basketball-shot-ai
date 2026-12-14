"""Exploratory risk-coverage analysis after the frozen V1 certificate failed."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_itto_reacquisition_certificate import extract_events, load_pair


def summarize(events, accepted):
    rows = []
    for event, keep in zip(events, accepted):
        if keep:
            rows.append((event["video"], event["errors"]["mean"]))
    by_video = defaultdict(list)
    for video, error in rows:
        by_video[video].append(error)
    return {
        "accepted": len(rows),
        "coverage_fraction": len(rows) / len(events),
        "event_mean_error": float(np.mean([r[1] for r in rows])) if rows else None,
        "event_failure_rate_gt16": float(np.mean([r[1] > 16 for r in rows])) if rows else None,
        "event_failure_rate_gt32": float(np.mean([r[1] > 32 for r in rows])) if rows else None,
        "video_macro_mean_error": float(np.mean([np.mean(v) for v in by_video.values()])) if by_video else None,
        "video_macro_failure_rate_gt16": float(np.mean([np.mean(np.asarray(v) > 16) for v in by_video.values()])) if by_video else None,
        "videos_represented": len(by_video),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proxy-root", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    split_events = {}
    for split in ("train", "test"):
        events = []
        for row in selection["selected"][split]:
            events.extend(extract_events(row["video_id"], load_pair(args.proxy_root, row["video_id"])))
        split_events[split] = events
    train, test = split_events["train"], split_events["test"]
    result = {"analysis": "exploratory_after_frozen_v1_rejection", "scores": {}}
    score_functions = {
        "occlusion_length": lambda e: e["gap"],
        "tracker_disagreement": lambda e: e["disagreement"],
        "either_tracker_invisible": lambda e: int(e["either_invisible"]),
    }
    for name, fn in score_functions.items():
        train_scores = np.asarray([fn(e) for e in train], float)
        test_scores = np.asarray([fn(e) for e in test], float)
        result["scores"][name] = {}
        for target_keep in (0.5, 0.7, 0.8, 0.9):
            threshold = float(np.quantile(train_scores, target_keep, method="higher"))
            accepted = test_scores <= threshold
            result["scores"][name][str(target_keep)] = {
                "train_threshold": threshold,
                **summarize(test, accepted),
            }
    result["all_events"] = summarize(test, np.ones(len(test), dtype=bool))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
