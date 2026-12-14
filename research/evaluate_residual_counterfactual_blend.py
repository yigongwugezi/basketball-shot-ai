"""Tune a raw-confidence-preserving blend on game9 and bootstrap external transfer."""

import argparse
import json
from pathlib import Path

import numpy as np


def aurc(labels, scores):
    order = np.argsort(-scores, kind="stable")
    failures = 1 - labels[order]
    return float(np.mean(np.cumsum(failures) / np.arange(1, len(failures) + 1)))


def safe(row):
    return int(row.get("safe", not (row["variant"] == "out_of_view"
                                     or row["argmax_error_px"] > 10)))


def pair_arrays(rows, evaluation, alpha, power):
    output = {}
    pairs = evaluation["shallow_boosted_clean_plus_unseen_corruption"]["by_unseen_corruption"]
    for variant, pair in pairs.items():
        indices = np.asarray(pair["test_indices"])
        raw = np.asarray([rows[index]["heatmap_max"] for index in indices])
        model = np.asarray(pair["scores"])
        labels = np.asarray([safe(rows[index]) for index in indices])
        score = raw + alpha * (model - raw) * (1 - raw) ** power
        output[variant] = {"indices": indices, "labels": labels, "raw": raw, "score": score}
    return output


def macro_delta(pairs):
    return float(np.mean([aurc(x["labels"], x["score"]) - aurc(x["labels"], x["raw"])
                          for x in pairs.values()]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--external-data", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--power", type=int)
    parser.add_argument("--group-field", default="video")
    args = parser.parse_args()

    training = json.loads(args.training_data.read_text(encoding="utf-8"))["results"]
    development = [row for row in training if row["split"] == "development"]
    external = json.loads(args.external_data.read_text(encoding="utf-8"))["results"]
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))

    if args.alpha is None:
        candidates = []
        for power in range(4):
            for alpha in np.linspace(0, 1, 21):
                pairs = pair_arrays(development, evaluation["development_results"], alpha, power)
                candidates.append((macro_delta(pairs), float(alpha), power))
        development_delta, alpha, power = min(candidates)
        selection = "grid search on game9 only"
    else:
        assert args.power is not None
        alpha, power = args.alpha, args.power
        development_delta = macro_delta(pair_arrays(
            development, evaluation["development_results"], alpha, power))
        selection = "fixed before external scoring"
    external_pairs = pair_arrays(external, evaluation["external_results"], alpha, power)

    videos = np.asarray([row[args.group_field] for row in external])
    unique_videos = np.unique(videos)
    rng = np.random.default_rng(0)
    bootstrap_deltas = []
    for _ in range(args.bootstrap):
        sampled = rng.choice(unique_videos, len(unique_videos), replace=True)
        replicate = []
        for pair in external_pairs.values():
            pair_videos = videos[pair["indices"]]
            take = np.concatenate([np.flatnonzero(pair_videos == video) for video in sampled])
            if len(np.unique(pair["labels"][take])) < 2:
                break
            replicate.append(aurc(pair["labels"][take], pair["score"][take])
                             - aurc(pair["labels"][take], pair["raw"][take]))
        if len(replicate) == len(external_pairs):
            bootstrap_deltas.append(float(np.mean(replicate)))
    bootstrap_deltas = np.asarray(bootstrap_deltas)

    per_variant = {}
    for variant, pair in external_pairs.items():
        raw_value = aurc(pair["labels"], pair["raw"])
        model_value = aurc(pair["labels"], pair["score"])
        per_variant[variant] = {"raw_aurc": raw_value, "blend_aurc": model_value,
                                "delta": model_value - raw_value}
    output = {
        "selection": selection,
        "formula": "raw + alpha * (selector - raw) * (1 - raw) ** power",
        "alpha": alpha, "power": power,
        "development_macro_delta": development_delta,
        "external_macro_delta": macro_delta(external_pairs),
        "external_by_unseen_corruption": per_variant,
        "external_video_cluster_bootstrap": {
            "replicates": len(bootstrap_deltas),
            "median_delta": float(np.median(bootstrap_deltas)),
            "delta_95pct_interval": np.quantile(bootstrap_deltas, [.025, .975]).tolist(),
            "probability_blend_better": float(np.mean(bootstrap_deltas < 0))}}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
