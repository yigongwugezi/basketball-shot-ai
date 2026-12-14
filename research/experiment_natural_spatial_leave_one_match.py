"""Natural-label leave-one-match audit of spatial evidence factorization."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate_residual_counterfactual_blend import aurc
from experiment_tristate_spatial_evidence import CACHE, FactorizedBinary, UnfactorizedWide


SEEDS = (17, 42, 101)
OUTPUT = Path(__file__).with_name("natural_spatial_leave_one_match_2026-09-28.json")


def train(network_type, images, labels, seed, device):
    torch.manual_seed(seed)
    network = network_type().to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    positive_weight = torch.tensor([float((labels == 0).sum() / (labels == 1).sum())],
                                   device=device)
    for _ in range(5):
        for ids in torch.randperm(len(labels)).split(64):
            logits = network(images[ids].to(device))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels[ids].to(device), pos_weight=positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return network.eval()


def scores(network, images, device):
    values = []
    with torch.inference_mode():
        for batch in images.split(256):
            values.append(network(batch.to(device)).sigmoid().cpu())
    return torch.cat(values).numpy()


def subset_result(rows, ids, wide, factorized, subset):
    selected = np.asarray([i for i in ids
                           if subset == "all" or subset == "hits" and rows[i]["hit"]
                           or subset == "inpaint_only" and not rows[i]["raw_report"]])
    truth = np.asarray([rows[i]["correct"] for i in selected], dtype=int)
    wide_value = aurc(truth, wide[selected])
    factorized_value = aurc(truth, factorized[selected])
    return {"samples": len(selected), "positives": int(truth.sum()),
            "unfactorized_wide_aurc": wide_value,
            "factorized_aurc": factorized_value,
            "delta": factorized_value - wide_value}


def main():
    torch.set_num_threads(4)
    data = np.load(CACHE)
    images = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    labels = torch.tensor([row["correct"] for row in rows], dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matches = sorted({row["match"] for row in rows})
    result = {"protocol": "NATURAL_SPATIAL_LEAVE_ONE_MATCH_FREEZE_2026-09-28.json",
              "folds": {}}
    for held in matches:
        train_ids = np.asarray([i for i, row in enumerate(rows) if row["match"] != held])
        test_ids = np.asarray([i for i, row in enumerate(rows) if row["match"] == held])
        wide_runs, factorized_runs = [], []
        for seed in SEEDS:
            wide_runs.append(scores(train(UnfactorizedWide, images[train_ids], labels[train_ids],
                                                seed, device), images, device))
            factorized_runs.append(scores(train(FactorizedBinary, images[train_ids], labels[train_ids],
                                                      seed, device), images, device))
        wide, factorized = np.mean(wide_runs, 0), np.mean(factorized_runs, 0)
        result["folds"][held] = {
            subset: subset_result(rows, test_ids, wide, factorized, subset)
            for subset in ("all", "hits", "inpaint_only")}
        print(json.dumps({"completed_fold": held, **result["folds"][held]["all"]}), flush=True)
    result["macro"] = {}
    for subset in ("all", "hits", "inpaint_only"):
        deltas = [result["folds"][match][subset]["delta"] for match in matches]
        result["macro"][subset] = {"delta": float(np.mean(deltas)),
                                    "matches_improved": f"{sum(value < 0 for value in deltas)}/4"}
    primary = result["macro"]["all"]
    result["decision"] = ("SURVIVES" if primary["delta"] < 0
                           and primary["matches_improved"] in ("3/4", "4/4")
                           else "DOES_NOT_SURVIVE")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
