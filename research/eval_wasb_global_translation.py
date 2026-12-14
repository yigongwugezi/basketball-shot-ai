"""Exploratory frozen global coordinate shift, fitted on public match7 only."""

import csv
import json
from collections import Counter
from math import dist
from pathlib import Path


DEV = Path("local/research/WASB_BADMINTON_DEV_20261003")
EXTERNAL = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
CLIPS = ("match144_000", "match151_000", "match153_000", "match154_000", "match173_000")


def score(rows, shift):
    counts = Counter()
    for gt, pred in rows:
        if gt is None:
            counts["fp2" if pred is not None else "tn"] += 1
        elif pred is None:
            counts["fn"] += 1
        elif dist(gt, (pred[0] + shift[0], pred[1] + shift[1])) < 4:
            counts["tp"] += 1
        else:
            counts["fp1"] += 1
    tp = counts["tp"]
    denominator = 2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"]
    return {**dict(counts), "f1": 2 * tp / denominator if denominator else 0}


def dev_rows(match):
    pred = json.loads((DEV / f"{match}_full_thr03_predictions.json").read_text())
    return [(row["gt_xy"], row["pred_xy"]) for row in pred]


def external_rows(clip):
    pred = json.loads((EXTERNAL / f"{clip}_thr03.json").read_text())
    rows = list(csv.DictReader((LABELS / f"{clip}_ball.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 50 and len(pred) == 249
    return [([float(row["X"]), float(row["Y"])] if int(row["Visibility"]) else None,
             pred[int(row["Frame"])]["pred_xy"]) for row in rows]


train = dev_rows("match7")
candidates = [(x / 2, y / 2) for x in range(-6, 7) for y in range(-6, 7)]
shift = min(candidates, key=lambda xy: (-score(train, xy)["f1"], xy[0] ** 2 + xy[1] ** 2, xy))
result = {
    "protocol": "Exploratory global translation after WASB .3: fit 0.5px grid [-3,3]^2 on public match7 F1 only, tie shortest then lexicographic; freeze to match10 and RacketVision five val matches. Original-image <4px, labels at nominal video frame f. No visibility changes. External matches already observed, not blind.",
    "fit_match": "match7",
    "shift_xy_px": shift,
    "sources": {},
}
external_all = []
for name, rows in (("match7", train), ("match10", dev_rows("match10")),
                   *((clip, external_rows(clip)) for clip in CLIPS)):
    result["sources"][name] = {"n": len(rows), "original": score(rows, (0, 0)), "shifted": score(rows, shift)}
    if name in CLIPS:
        external_all.extend(rows)
result["racketvision_pooled"] = {"n": len(external_all), "original": score(external_all, (0, 0)),
                                 "shifted": score(external_all, shift)}
path = EXTERNAL / "global_translation_baseline.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
