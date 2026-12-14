"""Multi-seed and capacity control for the frozen three-state spatial probe."""

import json
from pathlib import Path

import numpy as np
import torch

from evaluate_residual_counterfactual_blend import aurc
from experiment_tristate_spatial_evidence import (
    CACHE, predict, train_factorized_binary, train_tristate, train_unfactorized,
)


SEEDS = (17, 42, 101, 202, 303)
OUTPUT = Path(__file__).with_name("tristate_spatial_evidence_robustness_2026-09-28.json")


def macro_aurc(rows, scores):
    values = []
    for match in sorted({row["match"] for row in rows}):
        ids = np.asarray([i for i, row in enumerate(rows) if row["match"] == match])
        truth = np.asarray([rows[i]["correct"] for i in ids], dtype=int)
        values.append(aurc(truth, scores[ids]))
    return float(np.mean(values))


def main():
    torch.set_num_threads(4)
    data = np.load(CACHE)
    train_images = torch.from_numpy(data["train_images"].copy()).float().div_(255)
    train_labels = torch.from_numpy(data["train_labels"].astype(np.float32))
    test_images = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    for seed in SEEDS:
        unfactorized = predict(train_unfactorized(train_images, train_labels, device, seed),
                               test_images, device)
        factorized = predict(train_factorized_binary(train_images, train_labels, device, seed),
                             test_images, device)
        tristate = predict(train_tristate(train_images, train_labels, device, seed),
                           test_images, device, True)[:, 0]
        scores = {"unfactorized": macro_aurc(rows, unfactorized),
                  "factorized_binary": macro_aurc(rows, factorized),
                  "tristate_observed": macro_aurc(rows, tristate)}
        scores["tristate_minus_unfactorized"] = scores["tristate_observed"] - scores["unfactorized"]
        scores["tristate_minus_factorized_binary"] = scores["tristate_observed"] - scores["factorized_binary"]
        runs.append({"seed": seed, **scores})
        print(json.dumps(runs[-1]), flush=True)
    deltas = np.asarray([run["tristate_minus_factorized_binary"] for run in runs])
    result = {
        "protocol": "TRISTATE_SPATIAL_EVIDENCE_ROBUSTNESS_FREEZE_2026-09-28.json",
        "runs": runs,
        "summary": {
            "median_tristate_minus_factorized_binary": float(np.median(deltas)),
            "mean_tristate_minus_factorized_binary": float(np.mean(deltas)),
            "seeds_improved": f"{int(np.sum(deltas < 0))}/5",
        },
    }
    result["decision"] = ("SURVIVES" if np.median(deltas) < 0 and np.sum(deltas < 0) >= 4
                           else "DOES_NOT_SURVIVE")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
