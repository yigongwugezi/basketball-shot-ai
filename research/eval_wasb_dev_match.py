"""Score frozen WASB weak-candidate rules on public badminton development matches."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

np.Inf = np.inf  # Compatibility with released WASB code.
sys.path.insert(0, "local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
from utils.evaluator import Evaluator  # noqa: E402


root = Path("local/research/WASB_BADMINTON_DEV_20261003")
match, subset = sys.argv[1:3]
assert match in ("match7", "match10") and subset in ("first3", "full")
assert subset == "full" or match == "match7"
prefix = f"{match}_{subset}"
base = json.loads((root / f"{prefix}_thr05_predictions.json").read_text())
weak = json.loads((root / f"{prefix}_thr03_predictions.json").read_text())
assert len(base) == len(weak)
assert all(a["gt_xy"] == b["gt_xy"] and np.isclose(a["hm_max"], b["hm_max"])
           for a, b in zip(base, weak))

csv_dir = root / "datasets/badminton" / match / "csv"
clips = sorted(csv_dir.glob("*_ball.csv"))
if subset == "first3":
    clips = clips[:3]
spans = []
start = 0
for path in clips:
    labels = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    n = len(labels) // 3 * 3
    end = start + n
    assert all(int(row["Frame"]) == i for i, row in enumerate(labels))
    for row, sample in zip(labels[:n], base[start:end]):
        gt = [float(row["X"]), float(row["Y"])] if int(row["Visibility"]) == 1 else None
        assert sample["gt_xy"] == gt, (path, row, sample["gt_xy"])
    spans.append((path.stem.removesuffix("_ball"), start, end))
    start = end
assert start == len(base), (start, len(base))


def score(rows):
    ev = Evaluator({"runner": {"eval": {"dist_threshold": 4}}})
    for row in rows:
        pred, gt = row["pred_xy"], row["gt_xy"]
        ev.eval_single_frame(pred or (0, 0), pred is not None,
                             row["pred_score"] or 0, gt or (0, 0), gt is not None)
    return {"tp": ev.tp_all, "tn": ev.tn_all, "fp1": ev.fp1_all,
            "fp2": ev.fp2_all, "fn": ev.fn_all,
            "f1": round(ev.f1, 6), "ap": round(ev.ap, 6)}


gated = [dict(row) for row in base]
for _, first, last in spans:
    for i in range(first, last):
        old, new = base[i], weak[i]
        if old["pred_xy"] is not None or new["pred_xy"] is None:
            continue
        left, right = i - 1, i + 1
        while left >= first and base[left]["pred_xy"] is None:
            left -= 1
        while right < last and base[right]["pred_xy"] is None:
            right += 1
        if left < first or right >= last or right - left - 1 > 6:
            continue
        p, q = np.array(base[left]["pred_xy"]), np.array(base[right]["pred_xy"])
        interp = p + (q - p) * ((i - left) / (right - left))
        if np.linalg.norm(np.array(new["pred_xy"]) - interp) <= 32:
            gated[i] = dict(new)


def candidate_counts(reference, rows):
    counts = Counter()
    for old, new in zip(reference, rows):
        if old["pred_xy"] is not None or new["pred_xy"] is None:
            continue
        gt = new["gt_xy"]
        kind = ("false_presence" if gt is None else
                "correct" if np.linalg.norm(np.array(new["pred_xy"]) - gt) < 4
                else "wrong_location")
        counts[kind] += 1
    return dict(counts)


def summary(first, last):
    a, b, c = base[first:last], weak[first:last], gated[first:last]
    return {"frames": last - first, "threshold_05": score(a), "threshold_03": score(b),
            "fixed_gate": score(c), "weak_candidates": candidate_counts(a, b),
            "gate_accepted": candidate_counts(a, c)}


output = {"source": f"public TrackNetV2 Professional/{match}",
          "protocol": "original CSV, 4px, Step3, threshold .5/.3, fixed gap6 radius32",
          "overall": summary(0, len(base)),
          "by_clip": {name: summary(first, last) for name, first, last in spans}}
path = root / f"{prefix}_threshold_gate_comparison.json"
path.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(json.dumps(output, indent=2))
