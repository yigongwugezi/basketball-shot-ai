"""Select one weak-candidate threshold on match7; freeze it for match10."""

import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


root = Path("local/research/WASB_BADMINTON_DEV_20261003")
data = {}
for match in ("match7", "match10"):
    records = json.loads((root / f"{match}_weak_motion_diagnostic.json").read_text())["candidates"]
    baseline = json.loads((root / f"{match}_full_threshold_gate_comparison.json").read_text())["overall"]
    data[match] = records, baseline


def evaluate(match, feature, threshold):
    records, baseline = data[match]
    counts = {key: baseline["threshold_05"][key] for key in ("tp", "tn", "fp1", "fp2", "fn")}
    accepted = [item for item in records if item[feature] >= threshold]
    for item in accepted:
        if item["correct_4px"]:
            counts["tp"] += 1
            counts["fn"] -= 1
        elif item["gt_present"]:
            counts["fp1"] += 1
            counts["fn"] -= 1
        else:
            counts["tn"] -= 1
            counts["fp2"] += 1
    precision = counts["tp"] / (counts["tp"] + counts["fp1"] + counts["fp2"])
    recall = counts["tp"] / (counts["tp"] + counts["fn"])
    counts["f1"] = 2 * precision * recall / (precision + recall)
    counts["accepted"] = len(accepted)
    counts["correct_accepted"] = sum(item["correct_4px"] for item in accepted)
    assert sum(counts[key] for key in ("tp", "tn", "fp1", "fp2", "fn")) == baseline["frames"]
    return counts


result = {"rule": "maximize official F1 on public train match7, freeze threshold on match10",
          "candidates": "WASB 0.5 absent and 0.3 present; same original CSV, 4px, Step3"}
for match in data:
    assert abs(evaluate(match, "blob_score", float("inf"))["f1"]
               - data[match][1]["threshold_05"]["f1"]) < 1e-6
train = data["match7"][0]
model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=0))
model.fit([[item["blob_score"], item["motion_score"]] for item in train],
          [item["correct_4px"] for item in train])
for match in data:
    records = data[match][0]
    probabilities = model.predict_proba([[item["blob_score"], item["motion_score"]]
                                         for item in records])[:, 1]
    for item, probability in zip(records, probabilities):
        item["joint_score"] = float(probability)
for feature in ("motion_score", "blob_score", "joint_score"):
    records = data["match7"][0]
    thresholds = [float("inf")] + sorted({item[feature] for item in records}, reverse=True)
    best = max(thresholds, key=lambda t: (evaluate("match7", feature, t)["f1"], t))
    result[feature] = {"development_threshold": best,
                       "match7": evaluate("match7", feature, best),
                       "match10": evaluate("match10", feature, best)}
    print(feature, "threshold", best, "match7 F1", result[feature]["match7"]["f1"],
          "match10 F1", result[feature]["match10"]["f1"])
path = root / "weak_motion_vs_blob_frozen_threshold.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
