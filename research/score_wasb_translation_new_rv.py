"""Score a previously frozen WASB coordinate shift on unopened public val matches."""

import csv
import json
from collections import Counter
from math import dist
from pathlib import Path


HERE = Path(__file__).parent
FREEZE = json.loads((HERE / "wasb_translation_new_rv_freeze_2026-10-04.json").read_text())
ROOT = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
SHIFT = (1.5, 1.0)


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


result = {"freeze": FREEZE, "matches": {}}
all_pairs = {"official_05": [], "direct_03": []}
for key in FREEZE["keys"]:
    _, match, rally = key.split("/")
    clip = f"{match}_{rally}"
    label_rows = list(csv.DictReader((LABELS / f"{clip}_ball.csv").open(encoding="utf-8-sig")))
    high = json.loads((ROOT / f"{clip}_thr05.json").read_text())
    low = json.loads((ROOT / f"{clip}_thr03.json").read_text())
    assert len(label_rows) == 50 and len(high) == len(low) == 249
    pairs = {"official_05": [], "direct_03": []}
    for row in label_rows:
        index = int(row["Frame"])
        assert 0 <= index < 249
        gt = (float(row["X"]), float(row["Y"])) if int(row["Visibility"]) else None
        for name, pred in (("official_05", high[index]["pred_xy"]),
                           ("direct_03", low[index]["pred_xy"])):
            pairs[name].append((gt, pred))
            all_pairs[name].append((gt, pred))
    result["matches"][clip] = {
        "official_05": score(pairs["official_05"], (0, 0)),
        "direct_03": score(pairs["direct_03"], (0, 0)),
        "shifted_03": score(pairs["direct_03"], SHIFT),
    }
result["pooled"] = {"official_05": score(all_pairs["official_05"], (0, 0)),
                    "direct_03": score(all_pairs["direct_03"], (0, 0)),
                    "shifted_03": score(all_pairs["direct_03"], SHIFT)}
result["improved_matches"] = sum(x["shifted_03"]["f1"] > x["direct_03"]["f1"]
                                 for x in result["matches"].values())
result["decision_rule_met"] = (result["improved_matches"] >= 4 and
                               result["pooled"]["shifted_03"]["f1"] > result["pooled"]["direct_03"]["f1"])
path = ROOT / "global_translation_new_matches.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
