"""Same-frame sparse-label comparison of official TrackNetV3 and WASB on public RV."""

import csv
import json
import sys
from collections import Counter
from math import dist
from pathlib import Path


CLIP = sys.argv[1]
assert CLIP in {f"match{x}_000" for x in (144, 151, 153, 154, 173)}
TRACKNET = Path("local/research/TrackNetV3_20261003/racketvision_val")
RV = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")


def score(pairs):
    counts = Counter()
    for gt, point in pairs:
        if gt is None:
            counts["fp2" if point is not None else "tn"] += 1
        elif point is None:
            counts["fn"] += 1
        else:
            counts["tp" if dist(gt, point) < 4 else "fp1"] += 1
    tp = counts["tp"]
    return {**dict(counts), "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


tracknet_rows = list(csv.DictReader((TRACKNET / f"{CLIP}_ball.csv").open(encoding="utf-8-sig")))
assert len({int(row["Frame"]) for row in tracknet_rows}) == len(tracknet_rows)
tracknet = {int(row["Frame"]): None if int(row["Visibility"]) == 0 else
            [float(row["X"]), float(row["Y"])] for row in tracknet_rows}
wasb = json.loads((RV / f"{CLIP}_thr03.json").read_text())
cached = json.loads((RV / f"motion_refinement_candidates_{CLIP}.json").read_text())
labels = list(csv.DictReader((LABELS / f"{CLIP}_ball.csv").open(encoding="utf-8-sig")))
assert len(labels) == len(cached) == 50 and len(wasb) == 249
pairs = {name: [] for name in ("tracknetv3", "wasb_03", "wasb_frame_difference")}
for row, candidate in zip(labels, cached):
    t = int(row["Frame"])
    assert candidate["t"] == t and t in tracknet and t < len(wasb)
    gt = [float(row["X"]), float(row["Y"])] if int(row["Visibility"]) else None
    assert candidate["gt_xy"] == gt
    pairs["tracknetv3"].append((gt, tracknet[t]))
    pairs["wasb_03"].append((gt, wasb[t]["pred_xy"]))
    pairs["wasb_frame_difference"].append((gt, candidate["candidate_xy"]))
result = {"protocol": f"Public RacketVision {CLIP}, original author sparse CSV Frame=f, same original-image <4px and five classes, official published TrackNetV3/InpaintNet weights and WASB 0.3; 50 labels, one clip exploratory.",
          "clip": CLIP, "tracknet_output_frames": len(tracknet_rows),
          "scores": {name: score(value) for name, value in pairs.items()}}
out = TRACKNET / f"{CLIP}_common_scores.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(out, result, flush=True)
