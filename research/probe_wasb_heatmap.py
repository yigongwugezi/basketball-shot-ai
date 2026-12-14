"""Measure frozen WASB heatmap response at public ground-truth ball locations."""

import json
import os
import runpy
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

src = Path("local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
sys.path.insert(0, str(src))
np.Inf = np.inf  # Released code compatibility with NumPy 2.

from detectors.detector import TracknetV2Detector  # noqa: E402
from utils.evaluator import Evaluator  # noqa: E402

heatmaps = deque()
rows = []
eval_calls = 0
original_run = TracknetV2Detector.run_tensor
original_eval = Evaluator.eval_single_frame


def record_run(self, imgs, affine_mats):
    results, hms_vis = original_run(self, imgs, affine_mats)
    for batch in results:
        for frame in results[batch]:
            assert len(hms_vis[batch][frame]) == 1, "Expected one heatmap per Step=3 frame"
            heatmaps.append(hms_vis[batch][frame][0])
    return results, hms_vis


def record_eval(self, xy_pred, visi_pred, score_pred, xy_gt, visi_gt):
    global eval_calls
    result = original_eval(self, xy_pred, visi_pred, score_pred, xy_gt, visi_gt)
    if eval_calls % 2 == 0:  # The official runner evaluates each frame globally, then locally.
        item = heatmaps.popleft()
        hm, trans = item["hm"], item["trans"]  # trans maps heatmap pixels to source pixels.
        row = {
            "kind": next(k for k in ("tp", "tn", "fp1", "fp2", "fn") if result[k]),
            "gt_xy": [float(v) for v in xy_gt] if visi_gt else None,
            "pred_xy": [float(v) for v in xy_pred] if visi_pred else None,
            "pred_score": float(score_pred) if visi_pred else None,
            "hm_max": float(hm.max()),
            "gt_max_4px": None,
        }
        if visi_gt:
            gt = np.asarray(xy_gt, dtype=float)
            p = cv2.invertAffineTransform(trans) @ np.r_[gt, 1]
            x0, x1 = max(0, int(p[0]) - 3), min(hm.shape[1], int(p[0]) + 5)
            y0, y1 = max(0, int(p[1]) - 3), min(hm.shape[0], int(p[1]) + 5)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            xy = np.stack((xx, yy, np.ones_like(xx)), axis=-1) @ trans.T
            near = np.sum((xy - gt) ** 2, axis=-1) <= 16
            row["gt_max_4px"] = float(hm[y0:y1, x0:x1][near].max()) if near.any() else None
        rows.append(row)
    eval_calls += 1
    return result


TracknetV2Detector.run_tensor = record_run
Evaluator.eval_single_frame = record_eval
runpy.run_path(str(src / "main.py"), run_name="__main__")
assert eval_calls == 2 * len(rows) and not heatmaps
out = Path(os.environ["WASB_HEATMAP_OUT"])
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("Saved", len(rows), "frames to", out)
print("FN with GT response >= 0.5:", sum(r["kind"] == "fn" and r["gt_max_4px"] is not None and r["gt_max_4px"] >= 0.5 for r in rows))
