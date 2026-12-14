"""Transfer match7's frozen blob-score gate to public badminton test matches."""

import json
from collections import Counter
from math import dist
from pathlib import Path


source = Path(r"local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
base = json.loads((source / "badminton_full_thr05_predictions.json").read_text())
low = json.loads((source / "badminton_full_thr03_predictions.json").read_text())
assert len(base) == len(low) == 12627
assert all(a["gt_xy"] == b["gt_xy"] for a, b in zip(base, low))


def label(row):
    if row["gt_xy"] is None:
        return "fp2" if row["pred_xy"] is not None else "tn"
    if row["pred_xy"] is None:
        return "fn"
    return "tp" if dist(row["pred_xy"], row["gt_xy"]) < 4 else "fp1"


def evaluate(rows):
    c = Counter(label(row) for row in rows)
    precision = c["tp"] / (c["tp"] + c["fp1"] + c["fp2"])
    recall = c["tp"] / (c["tp"] + c["fn"])
    return {**c, "f1": 2 * precision * recall / (precision + recall)}


hybrid = [
    new if old["pred_xy"] is None and new["pred_xy"] is not None
    and new["pred_score"] >= 2.3423688 else old
    for old, new in zip(base, low)
]
result = {
    "protocol": "WASB badminton public test; original GT 4px Step3; blob score threshold 2.3423688 selected on public train match7 and unchanged here",
    "by_match": {},
}
start = 0
for match, length in (("test_match1", 4209), ("test_match2", 4227), ("test_match3", 4191)):
    end = start + length
    result["by_match"][match] = {
        "frames": length,
        "official_05": evaluate(base[start:end]),
        "direct_03": evaluate(low[start:end]),
        "hybrid_blob_frozen": evaluate(hybrid[start:end]),
        "accepted_categories": dict(Counter(
            label(hybrid[i]) for i in range(start, end)
            if base[i]["pred_xy"] is None and hybrid[i]["pred_xy"] is not None
        )),
    }
    start = end
assert start == 12627
result["overall"] = {
    "official_05": evaluate(base),
    "direct_03": evaluate(low),
    "hybrid_blob_frozen": evaluate(hybrid),
}
assert all(result["overall"]["official_05"].get(k, 0) == v for k, v in
           {"tp": 8960, "tn": 2031, "fp1": 639, "fp2": 157, "fn": 840}.items())
output = Path(r"local/research/WASB_BADMINTON_DEV_20261003/badminton_test_frozen_blob_gate.json")
output.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
