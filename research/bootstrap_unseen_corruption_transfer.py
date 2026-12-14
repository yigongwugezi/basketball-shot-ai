"""Cluster-bootstrap per-domain AURC gains for unseen-corruption transfer."""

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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--evaluation-key", required=True)
    parser.add_argument("--model", default="shallow_boosted_unseen_corruption")
    parser.add_argument("--split")
    parser.add_argument("--group-field", required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.data.read_text(encoding="utf-8"))["results"]
    if args.split:
        rows = [row for row in rows if row.get("split") == args.split]
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))[args.evaluation_key][args.model]
    labels = np.asarray([row.get("safe", not (row["variant"] == "out_of_view"
                                              or row["argmax_error_px"] > 10))
                         for row in rows], dtype=int)
    raw = np.asarray([row["heatmap_max"] for row in rows])
    model = np.asarray(evaluation["scores"])
    variants = np.asarray([row["variant"] for row in rows])
    groups = np.asarray([row[args.group_field] for row in rows])
    unique_groups = np.unique(groups)
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    valid_variants = [variant for variant in np.unique(variants)
                      if len(np.unique(labels[variants == variant])) == 2]

    rng = np.random.default_rng(0)
    deltas = {variant: [] for variant in valid_variants}
    macro = []
    for _ in range(args.replicates):
        sampled = rng.choice(unique_groups, len(unique_groups), replace=True)
        take = np.concatenate([group_indices[group] for group in sampled])
        replicate = []
        for variant in valid_variants:
            subset = take[variants[take] == variant]
            if len(np.unique(labels[subset])) < 2:
                continue
            delta = aurc(labels[subset], model[subset]) - aurc(labels[subset], raw[subset])
            deltas[variant].append(delta)
            replicate.append(delta)
        if len(replicate) == len(valid_variants):
            macro.append(float(np.mean(replicate)))

    def summarize(values):
        values = np.asarray(values)
        return {"replicates": len(values), "median_delta": float(np.median(values)),
                "delta_95pct_interval": np.quantile(values, [.025, .975]).tolist(),
                "probability_model_better": float(np.mean(values < 0))}

    output = {"groups": len(unique_groups), "samples": len(rows),
              "model": args.model, "valid_variants": valid_variants,
              "macro": summarize(macro),
              "by_variant": {variant: summarize(values) for variant, values in deltas.items()}}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
