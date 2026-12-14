"""Stress-test the counterfactual selector with video-cluster bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np


def aurc(labels, scores):
    order = np.argsort(-scores, kind="stable")
    failures = 1 - labels[order]
    return float(np.mean(np.cumsum(failures) / np.arange(1, len(failures) + 1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    prediction = json.loads(args.predictions.read_text(encoding="utf-8"))
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    rows = prediction["results"]
    labels = np.asarray([not (row["variant"] == "out_of_view" or row["argmax_error_px"] > 10)
                         for row in rows], dtype=int)
    raw = np.asarray([row["heatmap_max"] for row in rows])
    counterfactual = np.asarray(calibration["results"][
        "shallow_boosted_counterfactual_unseen_source_and_corruption"]["oof_scores"])
    videos = np.asarray([row["video"] for row in rows])
    sports = np.asarray([row["sport"] for row in rows])
    unique_videos = np.unique(videos)

    per_video = {}
    for video in unique_videos:
        take = videos == video
        per_video[Path(video).stem] = {
            "sport": str(sports[take][0]), "samples": int(take.sum()),
            "raw_aurc": aurc(labels[take], raw[take]),
            "counterfactual_aurc": aurc(labels[take], counterfactual[take])}
        per_video[Path(video).stem]["delta"] = (
            per_video[Path(video).stem]["counterfactual_aurc"]
            - per_video[Path(video).stem]["raw_aurc"])

    rng = np.random.default_rng(0)
    deltas = np.empty(args.bootstrap)
    indices = {video: np.flatnonzero(videos == video) for video in unique_videos}
    for i in range(args.bootstrap):
        sampled = rng.choice(unique_videos, size=len(unique_videos), replace=True)
        take = np.concatenate([indices[video] for video in sampled])
        deltas[i] = aurc(labels[take], counterfactual[take]) - aurc(labels[take], raw[take])

    by_sport = {}
    for sport in np.unique(sports):
        take = sports == sport
        by_sport[str(sport)] = {
            "raw_aurc": aurc(labels[take], raw[take]),
            "counterfactual_aurc": aurc(labels[take], counterfactual[take]),
            "delta": aurc(labels[take], counterfactual[take]) - aurc(labels[take], raw[take])}

    output = {
        "comparison": "strict unseen-source-and-corruption counterfactual vs raw heatmap confidence",
        "samples": len(rows), "video_clusters": len(unique_videos),
        "raw_aurc": aurc(labels, raw),
        "counterfactual_aurc": aurc(labels, counterfactual),
        "delta": aurc(labels, counterfactual) - aurc(labels, raw),
        "cluster_bootstrap": {
            "replicates": args.bootstrap,
            "delta_median": float(np.median(deltas)),
            "delta_95pct_interval": np.quantile(deltas, [.025, .975]).tolist(),
            "probability_counterfactual_better": float(np.mean(deltas < 0))},
        "by_sport": by_sport,
        "videos_improved": sum(item["delta"] < 0 for item in per_video.values()),
        "videos_worsened": sum(item["delta"] > 0 for item in per_video.values()),
        "per_video": per_video}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
