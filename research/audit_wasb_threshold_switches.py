"""Describe 0.5/0.3 prediction changes on public games; oracle is diagnostic only."""

import json
from collections import Counter
from math import dist
from pathlib import Path


def kind(row):
    gt = row["gt_xy"] if row.get("gt_vis", row["gt_xy"] is not None) else None
    pred = row["pred_xy"] if row.get("pred_vis", row["pred_xy"] is not None) else None
    if gt is None:
        return "fp2" if pred is not None else "tn"
    if pred is None:
        return "fn"
    return "tp" if dist(gt, pred) < 4 else "fp1"


def score(counts):
    tp = counts["tp"]
    return 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])


def inspect(high, low):
    assert len(high) == len(low)
    transition = Counter()
    changed = Counter()
    old_c, new_c, oracle_c = Counter(), Counter(), Counter()
    for old, new in zip(high, low):
        assert old["gt_xy"] == new["gt_xy"]
        assert old.get("gt_vis") == new.get("gt_vis")
        a, b = kind(old), kind(new)
        old_c[a] += 1
        new_c[b] += 1
        oracle_c["tp" if "tp" in (a, b) else "tn" if "tn" in (a, b) else a] += 1
        transition[f"{a}->{b}"] += 1
        av = old.get("pred_vis", old["pred_xy"] is not None)
        bv = new.get("pred_vis", new["pred_xy"] is not None)
        if av and bv and old["pred_xy"] != new["pred_xy"]:
            changed[f"{a}->{b}"] += 1
    return {
        "frames": len(high), "f1_high": score(old_c), "f1_low": score(new_c),
        "f1_pair_oracle_upper_bound": score(oracle_c),
        "pair_oracle_tp_gain_over_low": oracle_c["tp"] - new_c["tp"],
        "transitions": dict(transition), "changed_existing_point_transitions": dict(changed),
    }


result = {"protocol": "Same-frame original-label <4px. Oracle picks TP when either is TP, else TN when either is TN, else the 0.5 category; diagnostic upper bound, not executable; source/game is the comparison unit.", "units": {}}
badminton = Path("local/research/WASB_BADMINTON_DEV_20261003")
for match in (7, 10):
    high = json.loads((badminton / f"match{match}_full_thr05_predictions.json").read_text())
    low = json.loads((badminton / f"match{match}_full_thr03_predictions.json").read_text())
    result["units"][f"badminton_match{match}"] = inspect(high, low)

published = Path("local/data/public_data/downloads/blurball_public_audit_20260928/predictions")
for game in range(22, 26):
    root = Path("local/workspace/research_tmp") / f"BLURBALL_GAME{game}"
    low = json.loads((root / "wasb_endpoint_thr03_pred.json").read_text())
    high_path = root / "wasb_endpoint_thr05_pred.json"
    if high_path.is_file():
        high = json.loads(high_path.read_text())
    else:
        high = {}
        for clip, rows in low.items():
            original = json.loads((published / f"wasb_endpoint_best_{game}_{clip}.json").read_text())
            high[clip] = [{**row, "pred_xy": [original[f"{i:05d}"]["x"], original[f"{i:05d}"]["y"]],
                           "pred_vis": int(original[f"{i:05d}"]["visi"]),
                           "pred_score": original[f"{i:05d}"]["score"]}
                          for i, row in enumerate(rows)]
    assert high.keys() == low.keys()
    left = [row for clip in sorted(high) for row in high[clip]]
    right = [row for clip in sorted(low) for row in low[clip]]
    result["units"][f"blurball_game{game}"] = inspect(left, right)

out = Path("local/research/WASB_BADMINTON_DEV_20261003/threshold_switch_diagnostic.json")
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
for unit, info in result["units"].items():
    print(unit, info["frames"], round(info["f1_high"], 6), round(info["f1_low"], 6),
          round(info["f1_pair_oracle_upper_bound"], 6),
          info["pair_oracle_tp_gain_over_low"], sum(info["changed_existing_point_transitions"].values()))
