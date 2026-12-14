"""Compare frozen WASB thresholds and the fixed simple gate on one public dev clip."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

np.Inf = np.inf
sys.path.insert(0, "local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
from utils.evaluator import Evaluator  # noqa: E402


root = Path("local/research/WASB_BADMINTON_DEV_20261003")
base = json.loads((root / "match7_clip1_thr05_predictions.json").read_text())
weak = json.loads((root / "match7_clip1_thr03_predictions.json").read_text())
assert len(base) == len(weak) == 648
assert all(a["gt_xy"] == b["gt_xy"] and np.isclose(a["hm_max"], b["hm_max"])
           for a, b in zip(base, weak))


def score(rows):
    evaluator = Evaluator({"runner": {"eval": {"dist_threshold": 4}}})
    for row in rows:
        xy, gt = row["pred_xy"], row["gt_xy"]
        evaluator.eval_single_frame(xy or (0, 0), xy is not None,
                                    row["pred_score"] or 0, gt or (0, 0), gt is not None)
    return {"tp": evaluator.tp_all, "tn": evaluator.tn_all, "fp1": evaluator.fp1_all,
            "fp2": evaluator.fp2_all, "fn": evaluator.fn_all,
            "f1": round(evaluator.f1, 6), "ap": round(evaluator.ap, 6)}


gated = [dict(row) for row in base]
for i, (old, new) in enumerate(zip(base, weak)):
    if old["pred_xy"] is not None or new["pred_xy"] is None:
        continue
    left, right = i - 1, i + 1
    while left >= 0 and base[left]["pred_xy"] is None:
        left -= 1
    while right < len(base) and base[right]["pred_xy"] is None:
        right += 1
    if left < 0 or right >= len(base) or right - left - 1 > 6:
        continue
    p, q = np.array(base[left]["pred_xy"]), np.array(base[right]["pred_xy"])
    interpolation = p + (q - p) * ((i - left) / (right - left))
    if np.linalg.norm(np.array(new["pred_xy"]) - interpolation) <= 32:
        gated[i] = dict(new)


def candidate_counts(rows):
    categories = Counter()
    for old, new in zip(base, rows):
        if old["pred_xy"] is not None or new["pred_xy"] is None:
            continue
        gt = new["gt_xy"]
        if gt is None:
            categories["false_presence"] += 1
        elif np.linalg.norm(np.array(new["pred_xy"]) - gt) < 4:
            categories["correct"] += 1
        else:
            categories["wrong_location"] += 1
    return dict(categories)


output = {"source": "public TrackNetV2 Professional/match7/1_02_01", "frames": len(base),
          "threshold_05": score(base), "threshold_03": score(weak),
          "fixed_gate": score(gated), "weak_candidates": candidate_counts(weak),
          "gate_accepted": candidate_counts(gated)}
path = root / "match7_clip1_threshold_gate_comparison.json"
path.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(json.dumps(output, indent=2))
