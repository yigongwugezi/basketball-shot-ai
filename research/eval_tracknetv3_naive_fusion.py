"""Frozen no-training OR fusion on the 29 public badminton test clips."""

import csv
import json
from collections import Counter
from math import dist
from pathlib import Path


data = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/badminton")
wasb_dir = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
tracknet_dir = Path("local/research/TrackNetV3_20261003")
predictions = {
    "wasb_05": json.loads((wasb_dir / "badminton_full_thr05_predictions.json").read_text()),
    "wasb_03": json.loads((wasb_dir / "badminton_full_thr03_predictions.json").read_text()),
}


def category(pred, gt):
    if gt is None:
        return "fp2" if pred is not None else "tn"
    if pred is None:
        return "fn"
    return "tp" if dist(pred, gt) < 4 else "fp1"


def summary(counts):
    tp, fp, fn = counts["tp"], counts["fp1"] + counts["fp2"], counts["fn"]
    return {**counts, "f1": 2 * tp / (2 * tp + fp + fn)}


offset = 0
matches = {}
for match in (1, 2, 3):
    counts = {name: Counter() for name in ("wasb_05", "wasb_03", "tracknetv3", "or_05", "or_03")}
    for label_path in sorted((data / f"test_match{match}" / "csv").glob("*_ball.csv")):
        labels = list(csv.DictReader(label_path.open(encoding="utf-8-sig")))
        clip = label_path.name.removesuffix("_ball.csv")
        count = len(labels) // 3 * 3
        tracknet_path = tracknet_dir / f"match{match}" / f"{clip}_ball.csv"
        tracknet_rows = list(csv.DictReader(tracknet_path.open(encoding="utf-8-sig")))
        tracknet = {int(row["Frame"]): None if int(row["Visibility"]) == 0 else
                    [float(row["X"]), float(row["Y"])] for row in tracknet_rows}
        assert len(tracknet) == len(tracknet_rows) and set(range(count)) <= tracknet.keys()
        for i, label in enumerate(labels[:count]):
            gt = None if int(label["Visibility"]) == 0 else [float(label["X"]), float(label["Y"])]
            current = {name: predictions[name][offset + i]["pred_xy"] for name in predictions}
            current["tracknetv3"] = tracknet[i]
            current["or_05"] = current["wasb_05"] if current["wasb_05"] is not None else tracknet[i]
            current["or_03"] = current["wasb_03"] if current["wasb_03"] is not None else tracknet[i]
            assert predictions["wasb_05"][offset + i]["gt_xy"] == gt
            for name, xy in current.items():
                counts[name][category(xy, gt)] += 1
        offset += count
    matches[str(match)] = {name: summary(value) for name, value in counts.items()}

assert offset == len(predictions["wasb_05"]) == len(predictions["wasb_03"]) == 12627
keys = ("tp", "tn", "fp1", "fp2", "fn")
pooled = {name: summary(sum((Counter({key: matches[str(match)][name].get(key, 0) for key in keys})
                             for match in (1, 2, 3)), Counter())) for name in matches["1"]}
for match, expected in (("1", 4209), ("2", 4227), ("3", 4191)):
    assert sum(matches[match]["wasb_05"].get(key, 0) for key in keys) == expected
result = {"protocol": "WASB 0.5 or 0.3 retained when present; otherwise TrackNetV3 published prediction; same original CSV, original-image <4px, Step3, no GT in rule; post-hoc exploratory on seen test", "matches": matches, "pooled": pooled}
output = tracknet_dir / "naive_or_fusion_full.json"
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({m: {name: round(row["f1"], 6) for name, row in values.items()}
                  for m, values in [*matches.items(), ("pooled", pooled)]}, indent=2))
