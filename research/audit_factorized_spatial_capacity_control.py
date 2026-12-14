"""Capacity-matched control for current/temporal spatial factorization."""

import json
from pathlib import Path

import numpy as np
import torch

from audit_tristate_spatial_evidence_robustness import SEEDS, macro_aurc
from experiment_tristate_spatial_evidence import (
    CACHE, FactorizedBinary, UnfactorizedWide, predict, train_factorized_binary,
    train_unfactorized_wide,
)


OUTPUT = Path(__file__).with_name("factorized_spatial_capacity_control_2026-09-28.json")


def parameters(network):
    return sum(value.numel() for value in network.parameters())


def main():
    torch.set_num_threads(4)
    data = np.load(CACHE)
    train_images = torch.from_numpy(data["train_images"].copy()).float().div_(255)
    train_labels = torch.from_numpy(data["train_labels"].astype(np.float32))
    test_images = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    counts = {"factorized": parameters(FactorizedBinary()),
              "unfactorized_wide": parameters(UnfactorizedWide())}
    assert abs(counts["factorized"] / counts["unfactorized_wide"] - 1) < .05, counts
    runs = []
    for seed in SEEDS:
        wide = predict(train_unfactorized_wide(train_images, train_labels, device, seed),
                       test_images, device)
        factorized = predict(train_factorized_binary(train_images, train_labels, device, seed),
                             test_images, device)
        wide_aurc, factorized_aurc = macro_aurc(rows, wide), macro_aurc(rows, factorized)
        runs.append({"seed": seed, "unfactorized_wide": wide_aurc,
                     "factorized": factorized_aurc,
                     "delta": factorized_aurc - wide_aurc})
        print(json.dumps(runs[-1]), flush=True)
    deltas = np.asarray([run["delta"] for run in runs])
    result = {
        "protocol": "FACTORIZED_SPATIAL_CAPACITY_CONTROL_FREEZE_2026-09-28.json",
        "parameters": counts,
        "runs": runs,
        "summary": {"median_delta": float(np.median(deltas)),
                    "mean_delta": float(np.mean(deltas)),
                    "seeds_improved": f"{int(np.sum(deltas < 0))}/5"},
    }
    result["decision"] = ("SURVIVES" if np.median(deltas) < 0 and np.sum(deltas < 0) >= 4
                           else "DOES_NOT_SURVIVE")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
