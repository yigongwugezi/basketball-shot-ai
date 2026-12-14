"""Diagnostic 10px localization tolerance on the same five public RV matches."""

import csv
import json
from collections import Counter
from math import dist
from pathlib import Path


TRACKNET = Path("local/research/TrackNetV3_20261003/racketvision_val")
RV = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
methods = ("tracknetv3", "wasb_03", "wasb_frame_difference")
results = {}
pooled = {name: Counter() for name in methods}
for match in (144, 151, 153, 154, 173):
    clip = f"match{match}_000"
    predictions = json.loads((RV / f"{clip}_thr03.json").read_text())
    candidate = {row["t"]: row["candidate_xy"] for row in json.loads((RV / f"motion_refinement_candidates_{clip}.json").read_text())}
    tracknet = {int(row["Frame"]): None if not int(row["Visibility"]) else (float(row["X"]), float(row["Y"]))
                for row in csv.DictReader((TRACKNET / f"{clip}_ball.csv").open(encoding="utf-8-sig"))}
    counts = {name: Counter() for name in methods}
    for row in csv.DictReader((LABELS / f"{clip}_ball.csv").open(encoding="utf-8-sig")):
        t = int(row["Frame"])
        gt = (float(row["X"]), float(row["Y"])) if int(row["Visibility"]) else None
        points = (tracknet[t], predictions[t]["pred_xy"], candidate[t])
        for name, point in zip(methods, points):
            if gt is None:
                kind = "fp2" if point is not None else "tn"
            elif point is None:
                kind = "fn"
            else:
                kind = "tp" if dist(gt, point) < 10 else "fp1"
            counts[name][kind] += 1
            pooled[name][kind] += 1
    results[clip] = {name: dict(value) for name, value in counts.items()}


def finish(counts):
    tp = counts.get("tp", 0)
    return {**dict(counts), "f1": 2 * tp / (2 * tp + counts.get("fp1", 0) + counts.get("fp2", 0) + counts.get("fn", 0))}


result = {"protocol": "Descriptive post-4px check on same prespecified five RV val matches, original-image <10px; no tuning or new predictions; one author source.",
          "matches": {clip: {name: finish(value) for name, value in methods.items()} for clip, methods in results.items()},
          "pooled": {name: finish(value) for name, value in pooled.items()}}
out = TRACKNET / "five_match_common_scores_10px.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(out, {name: value["f1"] for name, value in result["pooled"].items()}, flush=True)
