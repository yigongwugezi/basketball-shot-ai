"""Correct existing public BlurBall reports using its released Evaluator."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
sys.path[:0] = [str(ROOT / "deps"), str(ROOT / "blurball_source" / "src")]
from utils.evaluator import Evaluator  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main():
    changes = []
    cfg = OmegaConf.create({"runner": {"eval": {"dist_threshold": 4}}})
    for path in sorted(ROOT.glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if "predictions" not in item:
            continue
        before = digest(path)
        evaluator = Evaluator(cfg)
        predictions = {p["frame"]: p for p in item["predictions"]}
        with open(item["labels"], newline="", encoding="utf-8-sig") as f:
            labels = list(csv.DictReader(f))
        for row in labels:
            frame = int(row["Frame"])
            if frame not in predictions:
                continue  # official step=3 drops a final incomplete window
            p = predictions[frame]
            evaluator.eval_single_frame(
                (p["x"], p["y"]), p["visible"], p["score"],
                (float(row["X"]), float(row["Y"])), bool(int(row["Visibility"]))
            )
        assert evaluator.tp_all + evaluator.fp1_all + evaluator.fp2_all + evaluator.tn_all + evaluator.fn_all == len(item["rows"])
        old = item["strict_4px"]
        corrected = {
            "tp": evaluator.tp_all, "tn": evaluator.tn_all,
            "fp1": evaluator.fp1_all, "fp2": evaluator.fp2_all,
            "fp": evaluator.fp_all, "fn": evaluator.fn_all,
            "f1": evaluator.f1,
        }
        item["previous_incorrect_score"] = old
        item["strict_4px"] = corrected
        item["scoring_contract"] = "released utils.evaluator.Evaluator: mislocalized visible prediction is FP1 only"
        path.write_text(json.dumps(item, indent=2), encoding="utf-8")
        changes.append({"file": path.name, "old_sha256": before, "new_sha256": digest(path),
                        "old_f1": old["f1"], "corrected_f1": corrected["f1"]})
    target = ROOT / "scoring_correction_manifest.json"
    target.write_text(json.dumps(changes, indent=2), encoding="utf-8")
    print(json.dumps(changes, indent=2))
    print(target)


if __name__ == "__main__":
    main()
