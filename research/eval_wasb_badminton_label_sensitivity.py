"""Re-score frozen WASB outputs with TrackNetV3's corrected public test labels."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

np.Inf = np.inf
sys.path.insert(0, "local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
from utils.evaluator import Evaluator  # noqa: E402


root = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/badminton")
corrected = Path("local/data/model_zoo/TrackNetV3/TrackNetV3-master/corrected_test_label")
out = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
predictions = {
    name: json.loads((out / filename).read_text())
    for name, filename in {
        "wasb_05": "badminton_full_thr05_predictions.json",
        "wasb_03": "badminton_full_thr03_predictions.json",
        "gate": "badminton_full_gate_predictions.json",
    }.items()
}


def read_labels(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    return [([float(row["X"]), float(row["Y"])] if int(row["Visibility"]) == 1 else None)
            for row in rows]


raw_gt, corrected_gt, spans = [], [], []
for match in (1, 2, 3):
    first = len(raw_gt)
    for raw_path in sorted((root / f"test_match{match}" / "csv").glob("*_ball.csv")):
        correction_path = corrected / f"match{match}" / "corrected_csv" / raw_path.name
        raw = read_labels(raw_path)
        fixed = read_labels(correction_path)
        assert len(raw) == len(fixed)
        count = len(raw) // 3 * 3
        raw_gt.extend(raw[:count])
        corrected_gt.extend(fixed[:count])
    spans.append((f"test_match{match}", first, len(raw_gt)))

base = predictions["wasb_05"]
assert all(len(v) == len(raw_gt) for v in predictions.values())
assert all((a is None and b is None) or
           (a is not None and b is not None and np.allclose(a, b))
           for a, b in zip(raw_gt, (row["gt_xy"] for row in base)))


def score(rows, labels, tolerance=4):
    ev = Evaluator({"runner": {"eval": {"dist_threshold": tolerance}}})
    for row, gt in zip(rows, labels):
        pred = row["pred_xy"]
        ev.eval_single_frame(pred or (0, 0), pred is not None, row.get("pred_score") or 0,
                             gt or (0, 0), gt is not None)
    return {"tp": ev.tp_all, "tn": ev.tn_all, "fp1": ev.fp1_all,
            "fp2": ev.fp2_all, "fn": ev.fn_all,
            "f1": round(ev.f1, 6), "ap": round(ev.ap, 6)}


def accepted_stats(labels):
    accepted = [(gate["pred_xy"], gt) for old, gate, gt in
                zip(predictions["wasb_05"], predictions["gate"], labels)
                if old["pred_xy"] is None and gate["pred_xy"] is not None]
    correct = sum(gt is not None and np.linalg.norm(np.asarray(pred) - gt) < 4
                  for pred, gt in accepted)
    absent = sum(gt is None for _, gt in accepted)
    return {"accepted": len(accepted), "correct": int(correct),
            "wrong_location": int(len(accepted) - correct - absent), "false_presence": absent}


result = {"changed_scored_frames": sum(a != b for a, b in zip(raw_gt, corrected_gt)),
          "visibility_changed": int(sum((a is None) != (b is None) for a, b in zip(raw_gt, corrected_gt))),
          "visible_position_changed_at_least_4px": int(sum(
              a is not None and b is not None and np.linalg.norm(np.asarray(a) - b) >= 4
              for a, b in zip(raw_gt, corrected_gt))),
          "by_label_contract": {}, "source_10px_sensitivity": {}}
for contract, labels in (("wasb_original", raw_gt), ("tracknetv3_corrected", corrected_gt)):
    result["by_label_contract"][contract] = {
        "overall": {name: score(rows, labels) for name, rows in predictions.items()},
        "gate_accepted": accepted_stats(labels),
        "by_match": {match: {name: score(rows[first:last], labels[first:last])
                            for name, rows in predictions.items()}
                     for match, first, last in spans},
    }
    result["source_10px_sensitivity"][contract] = {
        name: score(rows, labels, tolerance=10) for name, rows in predictions.items()
    }

path = out / "badminton_label_contract_sensitivity.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Changed scored frames:", result["changed_scored_frames"])
for contract, data in result["by_label_contract"].items():
    print(contract, data["overall"])
print("Saved", path)
