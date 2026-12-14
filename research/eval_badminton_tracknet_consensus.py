"""Develop one weak-candidate agreement gate on match7, freeze for match10."""

import csv
import json
from collections import Counter
from math import dist, inf
from pathlib import Path


root = Path("local/research/WASB_BADMINTON_DEV_20261003")
tracknet = Path("local/research/TrackNetV3_20261003/development")


def category(pred, gt):
    if gt is None:
        return "fp2" if pred is not None else "tn"
    if pred is None:
        return "fn"
    return "tp" if dist(pred, gt) < 4 else "fp1"


def summary(counts):
    tp, fp, fn = counts["tp"], counts["fp1"] + counts["fp2"], counts["fn"]
    return {**counts, "f1": 2 * tp / (2 * tp + fp + fn)}


data = {}
for match in (7, 10):
    old = json.loads((root / f"match{match}_full_thr05_predictions.json").read_text())
    low = json.loads((root / f"match{match}_full_thr03_predictions.json").read_text())
    assert len(old) == len(low)
    rows = []
    offset = 0
    for label_path in sorted((root / "datasets/badminton" / f"match{match}" / "csv").glob("*_ball.csv")):
        labels = list(csv.DictReader(label_path.open(encoding="utf-8-sig")))
        clip = label_path.name.removesuffix("_ball.csv")
        count = len(labels) // 3 * 3
        path = tracknet / f"match{match}" / f"{clip}_ball.csv"
        tn_rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
        tn = {int(row["Frame"]): None if int(row["Visibility"]) == 0 else
              [float(row["X"]), float(row["Y"])] for row in tn_rows}
        assert len(tn) == len(tn_rows) and set(range(count)) <= tn.keys()
        for i, label in enumerate(labels[:count]):
            gt = None if int(label["Visibility"]) == 0 else [float(label["X"]), float(label["Y"])]
            a, b = old[offset + i], low[offset + i]
            assert a["gt_xy"] == b["gt_xy"] == gt
            weak = a["pred_xy"] is None and b["pred_xy"] is not None
            agreement = dist(b["pred_xy"], tn[i]) if weak and tn[i] is not None else inf
            rows.append({"clip": clip, "frame": i, "gt": gt, "high": a["pred_xy"],
                         "low": b["pred_xy"], "tracknet": tn[i], "agreement_px": agreement,
                         "blob_score": b["pred_score"], "weak": weak})
        offset += count
    assert offset == len(old)
    data[match] = rows


def evaluate(rows, method, threshold=None):
    counts = Counter()
    accepted = Counter()
    for row in rows:
        pred = row["high"]
        if method == "low":
            pred = row["low"]
        elif method == "tracknet":
            pred = row["tracknet"]
        elif row["weak"]:
            select = (method == "score" and row["blob_score"] >= 2.3423688) or (
                method == "agreement" and row["agreement_px"] <= threshold)
            if select:
                pred = row["low"]
                accepted[category(pred, row["gt"])] += 1
        counts[category(pred, row["gt"])] += 1
    return {**summary(counts), "accepted_weak_categories": dict(accepted)}


thresholds = [-1] + sorted({row["agreement_px"] for row in data[7] if row["weak"]
                             and row["agreement_px"] < inf})
chosen = max(thresholds, key=lambda t: (evaluate(data[7], "agreement", t)["f1"], -t))
result = {"protocol": "WASB .5 absent/.3 present weak candidates; accept if released TrackNetV3 predicted a point within match7-selected original-image distance; optimize whole-match 4px F1 on match7 only; freeze once on match10; no GT in decision; exploratory, match10 aggregate seen before",
          "chosen_agreement_px": chosen, "matches": {}}
for match in (7, 10):
    rows = data[match]
    result["matches"][str(match)] = {method: evaluate(rows, method, chosen) for method in
                                      ("high", "low", "tracknet", "score", "agreement")}
    print(match, len(rows), {name: round(v["f1"], 6) for name, v in result["matches"][str(match)].items()})
result["candidate_counts"] = {str(match): sum(row["weak"] for row in data[match]) for match in data}
path = tracknet / "match7_to_match10_consensus.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("chosen agreement radius", chosen)
