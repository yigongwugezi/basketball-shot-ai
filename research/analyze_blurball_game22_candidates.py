"""Audit weak endpoint-WASB candidates on public BlurBall game 22."""

import json
import sys
from collections import Counter
from math import dist
from pathlib import Path


game = sys.argv[1] if len(sys.argv) > 1 else "22"
assert game in {"22", "23", "24", "25"}
root = Path(r"local/workspace/research_tmp") / f"BLURBALL_GAME{game}"
low = json.loads((root / "wasb_endpoint_thr03_pred.json").read_text())
if (root / "wasb_endpoint_thr05_pred.json").is_file():
    high = json.loads((root / "wasb_endpoint_thr05_pred.json").read_text())
else:
    published = Path(
        r"local/data/public_data/downloads/blurball_public_audit_20260928/predictions"
    )
    high = {}
    for clip, rows in low.items():
        original = json.loads((published / f"wasb_endpoint_best_{game}_{clip}.json").read_text())
        assert len(original) == len(rows)
        high[clip] = [
            {
                **row,
                "pred_xy": [original[f"{i:05d}"]["x"], original[f"{i:05d}"]["y"]],
                "pred_vis": int(original[f"{i:05d}"]["visi"]),
                "pred_score": original[f"{i:05d}"]["score"],
            }
            for i, row in enumerate(rows)
        ]


def category(row):
    if row["gt_vis"]:
        if not row["pred_vis"]:
            return "fn"
        return "tp" if dist(row["pred_xy"], row["gt_xy"]) < 4 else "fp1"
    return "fp2" if row["pred_vis"] else "tn"


def summarize(rows):
    counts = Counter(category(row) for row in rows)
    tp, fp, fn = counts["tp"], counts["fp1"] + counts["fp2"], counts["fn"]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {**counts, "f1": 2 * precision * recall / (precision + recall)}


result = {"by_clip": {}, "frozen_blob_threshold_from_badminton_match7": 2.3423688}
all_high, all_low, all_hybrid = [], [], []
for clip in sorted(high):
    left, right = high[clip], low[clip]
    assert len(left) == len(right)
    weak = []
    hybrid = []
    for old, new in zip(left, right):
        assert old["frame_path"] == new["frame_path"]
        assert old["gt_xy"] == new["gt_xy"] and old["gt_vis"] == new["gt_vis"]
        if not old["pred_vis"] and new["pred_vis"]:
            weak.append(new)
            hybrid.append(new if new["pred_score"] >= 2.3423688 else old)
        else:
            hybrid.append(old)
    all_high += left
    all_low += right
    all_hybrid += hybrid
    result["by_clip"][clip] = {
        "frames": len(left),
        "weak": len(weak),
        "weak_categories": dict(Counter(category(row) for row in weak)),
        "official_05": summarize(left),
        "direct_03": summarize(right),
        "hybrid_blob_frozen": summarize(hybrid),
    }

result["overall"] = {
    "frames": len(all_high),
    "official_05": summarize(all_high),
    "direct_03": summarize(all_low),
    "hybrid_blob_frozen": summarize(all_hybrid),
    "weak_categories": dict(
        Counter(
            category(new)
            for clip in high
            for old, new in zip(high[clip], low[clip])
            if not old["pred_vis"] and new["pred_vis"]
        )
    ),
    "category_transitions": {
        f"{old}->{new}": count
        for (old, new), count in Counter(
            (category(old), category(new))
            for clip in high
            for old, new in zip(high[clip], low[clip])
        ).items()
    },
}
oracle = [
    new if not old["pred_vis"] and new["pred_vis"] and category(new) == "tp" else old
    for clip in high
    for old, new in zip(high[clip], low[clip])
]
result["overall"]["weak_only_oracle_ceiling"] = summarize(oracle)
published_results = json.loads(
    (Path(__file__).parent / "blurball_cross_convention_wasb_endpoint_best_2026-09-28.json").read_text()
)["by_game"][game]["endpoint"]
assert all(result["overall"]["official_05"].get(k.lower(), 0) == published_results[k]
           for k in ("TP", "TN", "FP1", "FP2", "FN"))
assert result["overall"]["frames"] == sum(
    len(rows) for rows in low.values()
)
if game == "22":
    assert all(result["overall"]["direct_03"].get(k, 0) == v for k, v in
               {"tp": 3259, "tn": 59, "fp1": 111, "fp2": 1, "fn": 161}.items())
(root / f"game{game}_weak_candidate_audit.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print(json.dumps(result["overall"], indent=2))
