"""Plot independent-match evidence from frozen public RacketVision audits."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    shift = json.loads(args.shift.read_text(encoding="utf-8"))
    models = json.loads(args.models.read_text(encoding="utf-8"))
    colors = {"badminton": "#0072B2", "tabletennis": "#D55E00", "tennis": "#009E73"}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), constrained_layout=True)

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=1, linestyle="--")
    for sport, color in colors.items():
        group = [row for row in shift["matches"] if row["sport"] == sport and row["paired"]]
        ax.scatter([row["score"]["0"]["rate"] for row in group],
                   [row["score"]["1"]["rate"] for row in group],
                   s=26, alpha=0.75, color=color, label=f"{sport} (n={len(group)})")
    ax.set(xlim=(0, 1.03), ylim=(0, 1.03), xlabel="Nominal row: hits within 10 px",
           ylabel="Row +1: hits within 10 px", title="A. Sparse human ball anchors")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(alpha=0.15)

    ax = axes[1]
    by_model = models["models"]
    deltas = {}
    for name in ("crosslstm", "ball_only"):
        naive = by_model[name]["human"]["nominal"]["per_match"]
        corrected = by_model[name]["human"]["corrected"]["per_match"]
        deltas[name] = {k: naive[k]["mean_px"] - corrected[k]["mean_px"] for k in naive}
    keys = sorted(deltas["crosslstm"])
    ax.scatter([deltas["crosslstm"][k] for k in keys],
               [deltas["ball_only"][k] for k in keys],
               s=28, alpha=0.75, color="#0072B2")
    ax.axhline(0, color="0.6", linewidth=1, linestyle="--")
    ax.axvline(0, color="0.6", linewidth=1, linestyle="--")
    ax.plot([-10, 20], [-10, 20], color="0.75", linewidth=1, linestyle=":")
    ax.set(xlim=(-10, 20), ylim=(-10, 20), xlabel="CrossLSTM ADE reduction (px)",
           ylabel="Ball-only ADE reduction (px)", title="B. Same-anchor tennis forecast")
    ax.grid(alpha=0.15)

    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
