"""Paired cluster comparison of two fixed selective-localization scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_residual_counterfactual_blend import aurc, pair_arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--counterfactual-evaluation", type=Path, required=True)
    parser.add_argument("--uncertainty-evaluation", type=Path, required=True)
    parser.add_argument("--baseline-name", default="uncertainty")
    parser.add_argument("--baseline-alpha", type=float, default=.85)
    parser.add_argument("--baseline-power", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    rows = json.loads(args.data.read_text(encoding="utf-8"))["results"]
    cf_eval = json.loads(args.counterfactual_evaluation.read_text(encoding="utf-8"))["external_results"]
    un_eval = json.loads(args.uncertainty_evaluation.read_text(encoding="utf-8"))["external_results"]
    counterfactual = pair_arrays(rows, cf_eval, .85, 1)
    uncertainty = pair_arrays(rows, un_eval, args.baseline_alpha, args.baseline_power)
    videos = np.asarray([row["video"] for row in rows])
    matches = np.asarray([row["game"] for row in rows])

    def difference(group_values=None, sampled=None):
        values = []
        for variant in counterfactual:
            cf, un = counterfactual[variant], uncertainty[variant]
            assert np.array_equal(cf["indices"], un["indices"])
            take = np.arange(len(cf["labels"]))
            if group_values is not None:
                pair_groups = group_values[cf["indices"]]
                take = np.concatenate([np.flatnonzero(pair_groups == group) for group in sampled])
            if len(np.unique(cf["labels"][take])) < 2:
                return None
            values.append(aurc(cf["labels"][take], cf["score"][take]) -
                          aurc(un["labels"][take], un["score"][take]))
        return float(np.mean(values))

    def method_delta(pairs, group_values, sampled):
        values = []
        for pair in pairs.values():
            pair_groups = group_values[pair["indices"]]
            take = np.concatenate([np.flatnonzero(pair_groups == group) for group in sampled])
            if len(np.unique(pair["labels"][take])) < 2:
                return None
            values.append(aurc(pair["labels"][take], pair["score"][take]) -
                          aurc(pair["labels"][take], pair["raw"][take]))
        return float(np.mean(values))

    per_match = {}
    for match in np.unique(matches):
        per_match[match] = {
            "counterfactual_delta": method_delta(counterfactual, matches, [match]),
            "baseline_delta": method_delta(uncertainty, matches, [match]),
            "counterfactual_minus_baseline": difference(matches, [match])}
    rng = np.random.default_rng(0)
    unique_videos = np.unique(videos)
    boot = []
    for _ in range(args.bootstrap):
        value = difference(videos, rng.choice(unique_videos, len(unique_videos), replace=True))
        if value is not None:
            boot.append(value)
    boot = np.asarray(boot)
    result = {
        "metric": f"counterfactual blend AURC minus {args.baseline_name} blend AURC; negative favors counterfactual",
        "counterfactual": {"alpha": .85, "power": 1},
        "baseline": {"name": args.baseline_name, "alpha": args.baseline_alpha,
                     "power": args.baseline_power, "selection": "game9 only"},
        "macro_aurc_difference": difference(),
        "per_match_macro_aurc_difference": per_match,
        "video_cluster_bootstrap": {
            "replicates": len(boot), "median": float(np.median(boot)),
            "interval_95pct": np.quantile(boot, [.025, .975]).tolist(),
            "probability_counterfactual_better": float(np.mean(boot < 0))}}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
