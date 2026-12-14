"""Rescore frozen public predictions at fixed 4/8/12px diagnostic tolerances."""

import json
import math
from pathlib import Path


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
INPUTS = {
    "train6": ROOT / "rv_tabletennis_train_probe" / "balltrack_blurball_train_oracle.json",
    "val5_seen": ROOT / "balltrack_blurball_oracle_tabletennis_val.json",
}
OUTPUT = ROOT / "rv_tabletennis_train_probe" / "balltrack_blurball_tolerance_audit.json"


def kind(row, which, tolerance):
    visible = row["gt_visible"]
    bt, bb = row["balltrack"], row["blurball"]
    if which == "balltrack":
        point = bt
    elif which == "blurball":
        point = bb
    else:
        good = [p for p in (bt, bb) if p is not None and math.dist(p, row["gt"]) < tolerance]
        if visible:
            point = good[0] if good else (bt if bt is not None else bb)
        else:
            point = None if bt is None or bb is None else bt
    if not visible:
        return "tn" if point is None else "fp2"
    if point is None:
        return "fn"
    return "tp" if math.dist(point, row["gt"]) < tolerance else "fp1"


def tally(rows, which, tolerance):
    counts = {k: 0 for k in ("tp", "tn", "fp1", "fp2", "fn")}
    for row in rows:
        counts[kind(row, which, tolerance)] += 1
    tp = counts["tp"]
    return {"counts": counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def main():
    result = {}
    for source_name, path in INPUTS.items():
        source = json.loads(path.read_text(encoding="utf-8"))
        rows = [row for clip in source["clips"].values() for row in clip["details"]]
        result[source_name] = {}
        for tolerance in (4, 8, 12):
            scores = {model: tally(rows, model, tolerance)
                      for model in ("balltrack", "blurball", "oracle")}
            if tolerance == 4:
                for model in ("balltrack", "blurball", "oracle"):
                    key = "oracle_counts" if model == "oracle" else model
                    counts = {k: sum((clip[key] if model == "oracle" else clip[key]["counts"])[k]
                                     for clip in source["clips"].values())
                              for k in scores[model]["counts"]}
                    assert counts == scores[model]["counts"]
            result[source_name][str(tolerance)] = scores
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
