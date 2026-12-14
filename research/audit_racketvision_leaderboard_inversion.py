"""Compare dense pseudo-label and sparse-human rankings under one fixed LSTM protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr


SPORTS = ("badminton", "tabletennis", "tennis")
METHODS = ("pseudo_only", "human_only", "pseudo_plus_human", "residual_interpolation")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = {}
    for sport in SPORTS:
        leakage = json.loads((args.root / f"racketvision_{sport}_leakage_lstm_2026-09-22.json").read_text())
        sparse = json.loads((args.root / f"racketvision_{sport}_sparse_anchor_lstm_2026-09-22.json").read_text())
        residual = json.loads((args.root / f"racketvision_{sport}_interpolated_residual_targets_2026-09-22.json").read_text())
        source = {
            "pseudo_only": leakage["clip_disjoint_model"],
            "human_only": sparse["methods"]["human_only"],
            "pseudo_plus_human": sparse["methods"]["pseudo_plus_human_equal_weight"],
            "residual_interpolation": residual["result"],
        }
        rows = {
            method: {
                "pseudo_ADE_px": float(source[method]["pseudo_ADE_px"]),
                "human_clip_macro_ADE_px": float(source[method]["human_anchor_clip_macro_ADE_px"]),
            }
            for method in METHODS
        }
        pseudo_values = np.asarray([rows[m]["pseudo_ADE_px"] for m in METHODS])
        human_values = np.asarray([rows[m]["human_clip_macro_ADE_px"] for m in METHODS])
        pseudo_order = sorted(METHODS, key=lambda m: rows[m]["pseudo_ADE_px"])
        human_order = sorted(METHODS, key=lambda m: rows[m]["human_clip_macro_ADE_px"])
        tau = kendalltau(pseudo_values, human_values)
        rho = spearmanr(pseudo_values, human_values)
        pseudo_winner, human_winner = pseudo_order[0], human_order[0]
        table[sport] = {
            "methods": rows,
            "pseudo_ranking_best_to_worst": pseudo_order,
            "human_ranking_best_to_worst": human_order,
            "kendall_tau": float(tau.statistic),
            "spearman_rho": float(rho.statistic),
            "pseudo_winner": pseudo_winner,
            "human_winner": human_winner,
            "winner_changed": pseudo_winner != human_winner,
            "pseudo_winner_human_regret_fraction": (
                rows[pseudo_winner]["human_clip_macro_ADE_px"]
                / rows[human_winner]["human_clip_macro_ADE_px"] - 1
            ),
        }
    normalized = {}
    for method in METHODS:
        normalized[method] = {
            "mean_pseudo_ratio_to_sport_best": float(np.mean([
                table[s]["methods"][method]["pseudo_ADE_px"]
                / min(v["pseudo_ADE_px"] for v in table[s]["methods"].values())
                for s in SPORTS
            ])),
            "mean_human_ratio_to_sport_best": float(np.mean([
                table[s]["methods"][method]["human_clip_macro_ADE_px"]
                / min(v["human_clip_macro_ADE_px"] for v in table[s]["methods"].values())
                for s in SPORTS
            ])),
        }
    output = {
        "protocol": "Same ball-only LSTM architecture, optimizer, epochs, clip-disjoint training and fixed metadata-test evaluation subset; methods differ only in target supervision.",
        "caution": "Post-hoc audit on already observed test results; four related training variants are not a broad model zoo.",
        "sports": table,
        "cross_sport_normalized": normalized,
        "sports_with_winner_inversion": sum(v["winner_changed"] for v in table.values()),
    }
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
