"""Summarize frozen V3 seeds and bootstrap model winners by video."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


SOURCES = ("mask", "box", "point")
REFERENCES = (*SOURCES, "human")


def score(run: dict, model: str, reference: str) -> float:
    return run["models"][model]["by_reference"][reference]["video_macro_ADE_px"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    if sorted(run["seed"] for run in runs) != [7, 42, 123]:
        raise RuntimeError("expected exactly frozen seeds 7, 42, 123")
    hashes = {run["test_selection"]["sha256"] for run in runs}
    if hashes != {"24e956b407b83f531cb589107679e92fd247928068f892b78b5bd41f229a2143"}:
        raise RuntimeError(f"unexpected V3 selection hashes: {hashes}")

    result = {
        "protocol": "Frozen V3 three-seed summary; video is the resampling unit",
        "inputs": [str(path) for path in args.inputs],
        "seeds": [run["seed"] for run in runs],
        "scores_mean_std": {},
        "seed_winners": {},
    }
    for model in SOURCES:
        result["scores_mean_std"][model] = {}
        for reference in REFERENCES:
            values = np.asarray([score(run, model, reference) for run in runs])
            result["scores_mean_std"][model][reference] = {
                "mean_video_macro_ADE_px": float(values.mean()),
                "std_across_seeds_px": float(values.std()),
                "values_by_seed": {str(run["seed"]): score(run, model, reference) for run in runs},
            }

    winner_counts = {}
    for reference in REFERENCES:
        winners = [min(SOURCES, key=lambda model: score(run, model, reference)) for run in runs]
        result["seed_winners"][reference] = {
            str(run["seed"]): winner for run, winner in zip(runs, winners)
        }
        winner_counts[reference] = dict(Counter(winners))
    result["winner_counts"] = winner_counts

    mean_human = {
        model: result["scores_mean_std"][model]["human"]["mean_video_macro_ADE_px"]
        for model in SOURCES
    }
    human_best_model = min(SOURCES, key=mean_human.get)
    human_best = mean_human[human_best_model]
    regrets = {}
    for reference in SOURCES:
        proxy_winner = min(
            SOURCES,
            key=lambda model: result["scores_mean_std"][model][reference]["mean_video_macro_ADE_px"],
        )
        regrets[reference] = {
            "proxy_winner": proxy_winner,
            "human_regret_percent": 100 * (mean_human[proxy_winner] / human_best - 1),
        }
    result["mean_human_winner"] = human_best_model
    result["mean_human_regret_when_selected_by_proxy"] = regrets

    # Average each model's three-seed score within each video, then resample videos.
    first = runs[0]
    videos = sorted(first["models"]["mask"]["by_reference"]["human"]["per_video_ADE_px"])
    rng = np.random.default_rng(20260922)
    bootstrap_winners = {reference: Counter() for reference in REFERENCES}
    for _ in range(args.bootstrap):
        sampled = rng.choice(videos, size=len(videos), replace=True)
        for reference in REFERENCES:
            estimates = {}
            for model in SOURCES:
                per_video = []
                for uid in sampled:
                    per_video.append(
                        np.mean(
                            [
                                run["models"][model]["by_reference"][reference]["per_video_ADE_px"][uid]
                                for run in runs
                            ]
                        )
                    )
                estimates[model] = float(np.mean(per_video))
            bootstrap_winners[reference][min(SOURCES, key=estimates.get)] += 1
    result["video_bootstrap"] = {
        "replicates": args.bootstrap,
        "rng_seed": 20260922,
        "winner_probability": {
            reference: {
                model: bootstrap_winners[reference][model] / args.bootstrap for model in SOURCES
            }
            for reference in REFERENCES
        },
    }

    source_affinity_pass = all(winner_counts[source].get(source, 0) >= 2 for source in SOURCES)
    mismatch_pass = any(
        sum(
            result["seed_winners"][source][str(run["seed"])]
            != result["seed_winners"]["human"][str(run["seed"])]
            for run in runs
        )
        >= 2
        for source in SOURCES
    )
    regret_pass = any(row["human_regret_percent"] >= 10 for row in regrets.values())
    result["frozen_gate"] = {
        "source_affinity_pass": source_affinity_pass,
        "human_mismatch_pass": mismatch_pass,
        "material_regret_pass": regret_pass,
        "overall_pass": source_affinity_pass and mismatch_pass and regret_pass,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"winners": result["seed_winners"], "regrets": regrets, "gate": result["frozen_gate"]}, indent=2))


if __name__ == "__main__":
    main()
