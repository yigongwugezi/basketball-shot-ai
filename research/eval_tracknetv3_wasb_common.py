"""Score released TrackNetV3 and WASB predictions on identical public badminton frames."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

np.Inf = np.inf
sys.path.insert(0, "local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
from utils.evaluator import Evaluator  # noqa: E402


data = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/badminton")
fixed = Path("local/data/model_zoo/TrackNetV3/TrackNetV3-master/corrected_test_label")
wasb_dir = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
tracknet_dirs = [Path("local/research/TrackNetV3_20261003"),
                 Path("local/data/experiments/TRACKNETV3_COMMON_20261003")]
wasb = json.loads((wasb_dir / "badminton_full_thr05_predictions.json").read_text())
wasb_03 = json.loads((wasb_dir / "badminton_full_thr03_predictions.json").read_text())
gate = json.loads((wasb_dir / "badminton_full_gate_predictions.json").read_text())


def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))


def label_xy(row):
    return [float(row["X"]), float(row["Y"])] if int(row["Visibility"]) == 1 else None


def score(predictions, labels, tolerance):
    ev = Evaluator({"runner": {"eval": {"dist_threshold": tolerance}}})
    for xy, gt in zip(predictions, labels):
        ev.eval_single_frame(xy or (0, 0), xy is not None, 1.0 if xy is not None else 0.0,
                             gt or (0, 0), gt is not None)
    return {"tp": ev.tp_all, "tn": ev.tn_all, "fp1": ev.fp1_all,
            "fp2": ev.fp2_all, "fn": ev.fn_all, "f1": round(ev.f1, 6)}


def candidate_diagnostic(wasb_predictions, tracknet_predictions, labels, tolerance):
    """Count possible rescues and new errors; this is an oracle diagnostic only."""
    def correct(xy, gt):
        return xy is not None and gt is not None and np.linalg.norm(np.array(xy) - gt) < tolerance

    return {
        "tracknet_correct_where_wasb_wrong_or_absent": int(sum(
            gt is not None and not correct(w, gt) and correct(t, gt)
            for w, t, gt in zip(wasb_predictions, tracknet_predictions, labels)
        )),
        "tracknet_false_presence_where_wasb_absent": int(sum(
            gt is None and w is None and t is not None
            for w, t, gt in zip(wasb_predictions, tracknet_predictions, labels)
        )),
    }


offset = 0
results = {}
for match in (1, 2, 3):
    for raw_path in sorted((data / f"test_match{match}" / "csv").glob("*_ball.csv")):
        raw = read_csv(raw_path)
        clip = raw_path.name.removesuffix("_ball.csv")
        count = len(raw) // 3 * 3
        current_wasb = wasb[offset:offset + count]
        current_03 = wasb_03[offset:offset + count]
        current_gate = gate[offset:offset + count]
        offset += count
        raw_gt = [label_xy(row) for row in raw[:count]]
        assert len(current_wasb) == count
        assert len(current_03) == len(current_gate) == count
        assert all((a is None and b is None) or
                   (a is not None and b is not None and np.allclose(a, b))
                   for a, b in zip(raw_gt, (row["gt_xy"] for row in current_wasb)))

        prediction_file = next((directory / f"match{match}" / f"{clip}_ball.csv"
                                for directory in tracknet_dirs
                                if (directory / f"match{match}" / f"{clip}_ball.csv").is_file()), None)
        if prediction_file is None:
            continue
        predicted = {int(row["Frame"]): label_xy(row) for row in read_csv(prediction_file)}
        assert all(i in predicted for i in range(count)), prediction_file
        assert len(predicted) == len(read_csv(prediction_file)), prediction_file
        corrected_gt = [label_xy(row) for row in
                        read_csv(fixed / f"match{match}" / "corrected_csv" / raw_path.name)[:count]]
        wasb_xy = [row["pred_xy"] for row in current_wasb]
        tracknet_xy = [predicted[i] for i in range(count)]
        item = {"frames": count, "prediction_file": str(prediction_file), "score": {}}
        for contract, labels in (("original", raw_gt), ("corrected", corrected_gt)):
            item["score"][contract] = {}
            for tolerance in (4, 10):
                item["score"][contract][str(tolerance)] = {
                    "wasb_05": score(wasb_xy, labels, tolerance),
                    "wasb_03": score([row["pred_xy"] for row in current_03], labels, tolerance),
                    "gate": score([row["pred_xy"] for row in current_gate], labels, tolerance),
                    "tracknetv3": score(tracknet_xy, labels, tolerance),
                    "candidate_diagnostic": candidate_diagnostic(wasb_xy, tracknet_xy, labels, tolerance),
                }
        results[f"match{match}/{clip}"] = item

assert offset == len(wasb)
assert results, "No TrackNetV3 prediction CSV found"
output = {"scored_clips": len(results), "clips": results}
path = tracknet_dirs[0] / "common_scores.json"
path.write_text(json.dumps(output, indent=2), encoding="utf-8")
print("Saved", len(results), "clips to", path)
for clip, item in results.items():
    print(clip, item["frames"], item["score"]["original"]["4"])
