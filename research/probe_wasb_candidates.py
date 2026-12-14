"""Record official WASB candidates for one public diagnostic clip."""

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

src = Path("local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
sys.path.insert(0, str(src))
np.Inf = np.inf  # Compatibility with the released code on NumPy 2.

from trackers.online import OnlineTracker  # noqa: E402
from utils.evaluator import Evaluator  # noqa: E402

candidates = []
decisions = []
original_update = OnlineTracker.update
original_eval = Evaluator.eval_single_frame


def record_update(self, frame_dets):
    candidates.append([{"xy": [float(v) for v in d["xy"]], "score": float(d["score"])} for d in frame_dets])
    return original_update(self, frame_dets)


def record_eval(self, xy_pred, visi_pred, score_pred, xy_gt, visi_gt):
    result = original_eval(self, xy_pred, visi_pred, score_pred, xy_gt, visi_gt)
    decisions.append({
        "gt_xy": [float(v) for v in xy_gt] if visi_gt else None,
        "kind": next(k for k in ("tp", "tn", "fp1", "fp2", "fn") if result[k]),
    })
    return result


OnlineTracker.update = record_update
Evaluator.eval_single_frame = record_eval
runpy.run_path(str(src / "main.py"), run_name="__main__")

assert len(decisions) == 2 * len(candidates)
assert decisions[::2] == decisions[1::2]
rows = []
for i, (d, c) in enumerate(zip(decisions[::2], candidates)):
    gt = d["gt_xy"]
    hits = [x for x in c if gt and np.linalg.norm(np.array(x["xy"]) - gt) <= 4]
    rows.append({"frame": i, **d, "candidate_count": len(c), "within_4px": len(hits), "best_hit_score": max((x["score"] for x in hits), default=None)})

out = Path(os.environ["WASB_CANDIDATE_OUT"])
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("FN with candidate:", sum(r["kind"] == "fn" and r["within_4px"] > 0 for r in rows), "/", sum(r["kind"] == "fn" for r in rows))
print("Saved", out)
