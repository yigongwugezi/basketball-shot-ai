"""Summarize ITTO-MOSE cross-tracker seeds with video-level bootstrap."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


SOURCES = ("cotracker_online", "tapir")
REFERENCES = (*SOURCES, "human")


def value(run, model, reference):
    return run["models"][model]["by_reference"][reference]["video_macro_ADE_px_256"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    if sorted(run["seed"] for run in runs) != [7, 42, 123]:
        raise RuntimeError("expected frozen seeds 7, 42, 123")
    result = {"seeds": [run["seed"] for run in runs], "scores": {}, "seed_winners": {}}
    for model in SOURCES:
        result["scores"][model] = {}
        for reference in REFERENCES:
            values = np.asarray([value(run, model, reference) for run in runs])
            result["scores"][model][reference] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "by_seed": {str(run["seed"]): value(run, model, reference) for run in runs},
            }
    counts = {}
    for reference in REFERENCES:
        winners = {str(run["seed"]): min(SOURCES, key=lambda model: value(run, model, reference)) for run in runs}
        result["seed_winners"][reference] = winners
        counts[reference] = dict(Counter(winners.values()))
    result["winner_counts"] = counts

    videos = sorted(
        runs[0]["models"][SOURCES[0]]["by_reference"]["human"]["per_video_ADE_px_256"]
    )
    rng = np.random.default_rng(20260922)
    boot = {reference: Counter() for reference in REFERENCES}
    for _ in range(args.bootstrap):
        sampled = rng.choice(videos, len(videos), replace=True)
        for reference in REFERENCES:
            estimates = {}
            for model in SOURCES:
                estimates[model] = float(
                    np.mean(
                        [
                            np.mean(
                                [
                                    run["models"][model]["by_reference"][reference]["per_video_ADE_px_256"][uid]
                                    for run in runs
                                ]
                            )
                            for uid in sampled
                        ]
                    )
                )
            boot[reference][min(SOURCES, key=estimates.get)] += 1
    result["video_bootstrap_winner_probability"] = {
        reference: {model: boot[reference][model] / args.bootstrap for model in SOURCES}
        for reference in REFERENCES
    }

    mean_human = {model: result["scores"][model]["human"]["mean"] for model in SOURCES}
    human_winner = min(SOURCES, key=mean_human.get)
    regrets = {}
    for reference in SOURCES:
        proxy_winner = min(SOURCES, key=lambda model: result["scores"][model][reference]["mean"])
        regrets[reference] = {
            "proxy_winner": proxy_winner,
            "human_regret_percent": 100 * (mean_human[proxy_winner] / mean_human[human_winner] - 1),
        }
    result["mean_human_winner"] = human_winner
    result["mean_human_regret_when_selected_by_proxy"] = regrets
    affinity = all(counts[source].get(source, 0) >= 2 for source in SOURCES)
    mismatch = any(
        sum(
            result["seed_winners"][source][str(run["seed"])]
            != result["seed_winners"]["human"][str(run["seed"])]
            for run in runs
        )
        >= 2
        for source in SOURCES
    )
    regret = any(row["human_regret_percent"] >= 10 for row in regrets.values())
    result["frozen_gate"] = {
        "source_affinity_pass": affinity,
        "human_mismatch_pass": mismatch,
        "material_regret_pass": regret,
        "overall_pass": affinity and mismatch and regret,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"winners": result["seed_winners"], "bootstrap": result["video_bootstrap_winner_probability"], "regrets": regrets, "gate": result["frozen_gate"]}, indent=2))


if __name__ == "__main__":
    main()
