"""Held-out table-tennis sparse-label gap baselines by whole match."""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

from probe_sparse_gap_baselines import one_clip


SPLIT = Path(__file__).with_name("racketvision_group_split_v1.json")
OUTPUT = Path(__file__).with_name("racketvision_table_group_val_gap_v1.json")
METHODS = ("persistence", "constant_velocity", "two_sided_linear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    groups = split["sports"]["tabletennis"]["splits"] if "sports" in split else split["splits"]
    val = groups["val"]
    selected = [("tabletennis", match, rally) for match, rally in val["clips"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        clips = list(pool.map(one_clip, selected))
    source_errors = defaultdict(lambda: defaultdict(list))
    source_clip_counts = defaultdict(int)
    for _, match, _, errors in clips:
        source_clip_counts[match] += 1
        for method in METHODS:
            source_errors[match][method].extend(errors[method])
    sources = {}
    for match in sorted(source_errors):
        errors = source_errors[match]
        sources[match] = {"clips": source_clip_counts[match],
                          "points": len(errors["persistence"]),
                          "mean_error_px": {method: mean(errors[method]) if errors[method] else None
                                            for method in METHODS}}
    evaluable = [match for match in sources if sources[match]["points"]]
    all_errors = {method: [error for _, _, _, clip in clips for error in clip[method]]
                  for method in METHODS}
    gains = [sources[match]["mean_error_px"]["persistence"]
             - sources[match]["mean_error_px"]["two_sided_linear"]
             for match in evaluable]
    rng = random.Random(20260921)
    draws = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(5000))
    result = {"revision": split["revision"], "split": args.split_file.name,
              "matches": len(sources), "evaluable_matches": len(evaluable),
              "clips": len(clips), "evaluable_points": len(all_errors["persistence"]),
              "micro_mean_error_px": {method: mean(all_errors[method]) for method in METHODS},
              "micro_median_error_px": {method: median(all_errors[method]) for method in METHODS},
              "source_macro_mean_error_px": {method: mean(
                  sources[match]["mean_error_px"][method] for match in evaluable)
                  for method in METHODS},
              "source_wins_vs_persistence": {method: sum(
                  sources[match]["mean_error_px"][method]
                  < sources[match]["mean_error_px"]["persistence"] for match in evaluable)
                  for method in METHODS if method != "persistence"},
              "source_macro_linear_gain_px": mean(gains),
              "source_bootstrap_95ci_linear_gain_px": [draws[125], draws[4874]],
              "sources": sources}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "sources"}, indent=2))


if __name__ == "__main__":
    main()
