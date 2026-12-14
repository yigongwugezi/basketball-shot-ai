"""Frozen cheap temporal selector for paired WASB thresholds on public games."""

import csv
import json
from collections import Counter
from math import dist
from pathlib import Path


def point(row):
    if row.get("pred_vis", row["pred_xy"] is not None):
        return row["pred_xy"]
    return None


def kind(row):
    gt = row["gt_xy"] if row.get("gt_vis", row["gt_xy"] is not None) else None
    pred = point(row)
    if gt is None:
        return "fp2" if pred is not None else "tn"
    if pred is None:
        return "fn"
    return "tp" if dist(pred, gt) < 4 else "fp1"


def evaluate(rows):
    counts = Counter(kind(row) for row in rows)
    tp = counts["tp"]
    return {**counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def select(high, low):
    assert len(high) == len(low)
    chosen = []
    decisions = Counter()
    for i, (old, new) in enumerate(zip(high, low)):
        assert old["gt_xy"] == new["gt_xy"]
        a, b = point(old), point(new)
        if a is None and b is not None and new["pred_score"] >= 2.3423688:
            chosen.append(new)
            decisions["weak_score_accept"] += 1
        elif a is not None and b is not None and 0 < i < len(high) - 1:
            left, right = point(high[i - 1]), point(high[i + 1])
            if left is not None and right is not None:
                expected = [(x + y) / 2 for x, y in zip(left, right)]
                if dist(a, b) >= 2 and dist(b, expected) + 1 < dist(a, expected):
                    chosen.append(new)
                    decisions["existing_switch_to_low"] += 1
                    continue
            chosen.append(old)
        else:
            chosen.append(old)
    return chosen, decisions


result = {
    "protocol": "No GT in selection. Score-gate weak candidates at match7-frozen blob score 2.3423688. For both-report point pairs at least 2 original-image px apart, switch .5 to .3 only when .3 is at least 1 px closer to midpoint of adjacent .5 points; no cross-clip anchors. No parameter fit here. Original-label <4px evaluation. Units are matches/games.",
    "units": {},
}


def record(unit, slices):
    old_all, low_all, score_all, selected_all = [], [], [], []
    decisions = Counter()
    for high, low in slices:
        selected, count = select(high, low)
        decisions.update(count)
        old_all += high
        low_all += low
        selected_all += selected
        score_all += [new if point(old) is None and point(new) is not None
                      and new["pred_score"] >= 2.3423688 else old
                      for old, new in zip(high, low)]
    result["units"][unit] = {
        "frames": len(old_all), "high": evaluate(old_all), "low": evaluate(low_all),
        "score_gate": evaluate(score_all), "temporal_pair_selector": evaluate(selected_all),
        "decisions": dict(decisions),
    }


badminton = Path("local/research/WASB_BADMINTON_DEV_20261003")
for match in (7, 10):
    high = json.loads((badminton / f"match{match}_full_thr05_predictions.json").read_text())
    low = json.loads((badminton / f"match{match}_full_thr03_predictions.json").read_text())
    labels = badminton / "datasets" / "badminton" / f"match{match}" / "csv"
    slices = []
    start = 0
    for path in sorted(labels.glob("*_ball.csv")):
        n = len(list(csv.DictReader(path.open(encoding="utf-8-sig")))) // 3 * 3
        slices.append((high[start:start+n], low[start:start+n]))
        start += n
    assert start == len(high) == len(low)
    record(f"badminton_match{match}", slices)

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
    record(f"blurball_game{game}", [(high[clip], low[clip]) for clip in sorted(high)])

out = Path("local/research/WASB_BADMINTON_DEV_20261003/temporal_pair_selector.json")
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
for unit, x in result["units"].items():
    print(unit, x["frames"], {k: round(x[k]["f1"], 6)
                              for k in ("high", "low", "score_gate", "temporal_pair_selector")},
          x["decisions"])
