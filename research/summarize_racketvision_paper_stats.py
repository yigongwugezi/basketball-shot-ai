"""Match-level descriptive intervals for the public RacketVision audit."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired_interval(values, rng, draws=20000):
    values = np.asarray(values, dtype=float)
    ids = rng.integers(0, len(values), size=(draws, len(values)))
    return {"matches": len(values), "mean": float(values.mean()),
            "bootstrap_95": np.quantile(values[ids].mean(axis=1), [.025, .975]).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shift", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    shift = json.loads(a.shift.read_text(encoding="utf-8"))
    models = json.loads(a.models.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20260927)
    out = {"description": "descriptive, post-audit match bootstrap; intervals are not blind-confirmatory",
           "seed": 20260927, "draws": 20000, "shift_hit_rate_difference": {},
           "tennis_human_ade_reduction_px": {}, "tennis_crosslstm_advantage_px": {}}
    for sport in ("badminton", "tabletennis", "tennis"):
        rows = [m for m in shift["matches"] if m["sport"] == sport and m["paired"]]
        differences = [m["score"]["1"]["rate"] - m["score"]["0"]["rate"] for m in rows]
        out["shift_hit_rate_difference"][sport] = paired_interval(differences, rng)
        out["shift_hit_rate_difference"][sport]["positive_matches"] = sum(d > 0 for d in differences)
    for name in ("crosslstm", "ball_only"):
        human = models["models"][name]["human"]
        nominal, corrected = human["nominal"]["per_match"], human["corrected"]["per_match"]
        keys = sorted(nominal)
        reduction = [nominal[k]["mean_px"] - corrected[k]["mean_px"] for k in keys]
        out["tennis_human_ade_reduction_px"][name] = paired_interval(reduction, rng)
        out["tennis_human_ade_reduction_px"][name]["positive_matches"] = sum(d > 0 for d in reduction)
    gaps = models["comparison"]["per_match_gap_px"]
    keys = sorted(gaps["nominal"])
    for timing in ("nominal", "corrected"):
        out["tennis_crosslstm_advantage_px"][timing] = paired_interval(
            [gaps[timing][k] for k in keys], rng)
    out["tennis_crosslstm_advantage_px"]["change_corrected_minus_nominal"] = paired_interval(
        [gaps["corrected"][k] - gaps["nominal"][k] for k in keys], rng)
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
