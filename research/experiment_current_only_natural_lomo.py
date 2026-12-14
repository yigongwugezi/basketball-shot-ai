"""Leave-one-match current-only versus three-frame candidate evidence ablation."""

import json
from pathlib import Path

import numpy as np
import torch

from experiment_natural_spatial_leave_one_match import SEEDS, scores, train
from experiment_tristate_spatial_evidence import CACHE, CurrentOnly, UnfactorizedWide
from evaluate_residual_counterfactual_blend import aurc


OUTPUT = Path(__file__).with_name("current_only_natural_lomo_2026-09-28.json")


def evaluate(rows, ids, temporal, current, subset):
    selected = np.asarray([i for i in ids
                           if subset == "all" or subset == "hits" and rows[i]["hit"]
                           or subset == "inpaint_only" and not rows[i]["raw_report"]])
    truth = np.asarray([rows[i]["correct"] for i in selected], dtype=int)
    temporal_value, current_value = aurc(truth, temporal[selected]), aurc(truth, current[selected])
    return {"samples": len(selected), "positives": int(truth.sum()),
            "three_frame_aurc": temporal_value, "current_only_aurc": current_value,
            "delta": current_value - temporal_value}


def main():
    torch.set_num_threads(4)
    data = np.load(CACHE)
    images = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    labels = torch.tensor([row["correct"] for row in rows], dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matches = sorted({row["match"] for row in rows})
    result = {"protocol": "CURRENT_ONLY_NATURAL_LOMO_FREEZE_2026-09-28.json", "folds": {}}
    for held in matches:
        train_ids = np.asarray([i for i, row in enumerate(rows) if row["match"] != held])
        test_ids = np.asarray([i for i, row in enumerate(rows) if row["match"] == held])
        temporal_runs, current_runs = [], []
        for seed in SEEDS:
            temporal_runs.append(scores(train(UnfactorizedWide, images[train_ids], labels[train_ids],
                                                    seed, device), images, device))
            current_runs.append(scores(train(CurrentOnly, images[train_ids], labels[train_ids],
                                               seed, device), images, device))
        temporal, current = np.mean(temporal_runs, 0), np.mean(current_runs, 0)
        result["folds"][held] = {subset: evaluate(rows, test_ids, temporal, current, subset)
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
