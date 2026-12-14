"""Natural-label semantic audit of the surviving factorized spatial verifier."""

import json
from pathlib import Path

import numpy as np
import torch

from audit_tristate_spatial_evidence_robustness import SEEDS
from evaluate_residual_counterfactual_blend import aurc
from experiment_tristate_spatial_evidence import (
    CACHE, predict, train_factorized_binary, train_unfactorized_wide,
)
from pilot_paired_visual_evidence import attach_visibility


OUTPUT = Path(__file__).with_name("factorized_spatial_semantic_audit_2026-09-28.json")


def evaluate(rows, wide, factorized, subset, target):
    result, deltas = {}, []
    for match in sorted({row["match"] for row in rows}):
        ids = np.asarray([i for i, row in enumerate(rows)
                          if row["match"] == match
                          and (subset == "all" or subset == "hits" and row["hit"]
                               or subset == "inpaint_only" and not row["raw_report"])])
        truth = np.asarray([rows[i][target] if target == "correct"
                            else rows[i]["visibility"] > 0 for i in ids], dtype=int)
        wide_value, factorized_value = aurc(truth, wide[ids]), aurc(truth, factorized[ids])
        result[match] = {"samples": len(ids), "positives": int(truth.sum()),
                         "unfactorized_wide_aurc": wide_value,
                         "factorized_aurc": factorized_value,
                         "delta": factorized_value - wide_value}
        deltas.append(factorized_value - wide_value)
    result["macro"] = {"delta": float(np.mean(deltas)),
                       "matches_improved": f"{sum(value < 0 for value in deltas)}/4"}
    return result


def main():
    torch.set_num_threads(4)
    data = np.load(CACHE)
    train_images = torch.from_numpy(data["train_images"].copy()).float().div_(255)
    train_labels = torch.from_numpy(data["train_labels"].astype(np.float32))
    test_images = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    attach_visibility(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wide_scores, factorized_scores = [], []
    for seed in SEEDS:
        wide_scores.append(predict(train_unfactorized_wide(train_images, train_labels, device, seed),
                                   test_images, device))
        factorized_scores.append(predict(train_factorized_binary(
            train_images, train_labels, device, seed), test_images, device))
        print(json.dumps({"completed_seed": seed}), flush=True)
    wide, factorized = np.mean(wide_scores, axis=0), np.mean(factorized_scores, axis=0)
    result = {"protocol": "FACTORIZED_SPATIAL_SEMANTIC_AUDIT_FREEZE_2026-09-28.json",
              "ensemble_seeds": list(SEEDS), "results": {}}
    for target in ("correct", "visibility"):
        result["results"][target] = {
            subset: evaluate(rows, wide, factorized, subset, target)
            for subset in ("all", "hits", "inpaint_only")}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
