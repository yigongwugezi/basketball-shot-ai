"""Score frozen WASB thresholds on sparse public RacketVision badminton labels."""

import csv
import json
from collections import Counter
from math import dist
from pathlib import Path


SOURCE = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
OUTPUT = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
CLIPS = ("match144_000", "match151_000", "match153_000", "match154_000", "match173_000")


def kind(pred, gt):
    if gt is None:
        return "fp2" if pred is not None else "tn"
    if pred is None:
        return "fn"
    return "tp" if dist(pred, gt) < 4 else "fp1"


def summary(counts):
    tp, fp, fn = counts["tp"], counts["fp1"] + counts["fp2"], counts["fn"]
    return {**dict(counts), "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}


result = {
    "protocol": "Public RacketVision badminton val: five distinct match IDs, 50 sparse source labels each. Previously audited lag correction maps CSV Frame f to physical video frame f-1; original-image <4px, only annotated frames, no dummy CSV GT. Frozen WASB badminton weights Step3, 0.5/0.3, frozen match7 blob threshold 2.3423688. Also report nominal f sensitivity. No validation tuning.",
    "matches": {},
}
pooled = {alignment: {name: Counter() for name in ("high", "low", "score_gate")}
          for alignment in ("physical_f_minus_1", "nominal_f")}
for clip in CLIPS:
    high = json.loads((OUTPUT / f"{clip}_thr05.json").read_text())
    low = json.loads((OUTPUT / f"{clip}_thr03.json").read_text())
    assert len(high) == len(low) and len(high) % 3 == 0
    labels = list(csv.DictReader((SOURCE / f"{clip}_ball.csv").open(encoding="utf-8-sig")))
    assert len(labels) == 50 and len({int(row["Frame"]) for row in labels}) == 50
    record = {"labels": len(labels), "step3_frames": len(high), "alignments": {}}
    for alignment, offset in (("physical_f_minus_1", -1), ("nominal_f", 0)):
        counts = {name: Counter() for name in ("high", "low", "score_gate")}
        for label in labels:
            idx = int(label["Frame"]) + offset
            assert 0 <= idx < len(high)
            gt = [float(label["X"]), float(label["Y"])] if int(label["Visibility"]) else None
            old, new = high[idx], low[idx]
            a, b = old["pred_xy"], new["pred_xy"]
            choice = b if a is None and b is not None and new["pred_score"] >= 2.3423688 else a
            for name, pred in (("high", a), ("low", b), ("score_gate", choice)):
                outcome = kind(pred, gt)
                counts[name][outcome] += 1
                pooled[alignment][name][outcome] += 1
        record["alignments"][alignment] = {name: summary(c) for name, c in counts.items()}
    result["matches"][clip] = record
result["pooled"] = {alignment: {name: summary(c) for name, c in group.items()}
                    for alignment, group in pooled.items()}
path = OUTPUT / "five_match_sparse_label_scores.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result["pooled"], indent=2))
