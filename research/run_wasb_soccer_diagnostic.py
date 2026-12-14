"""Run WASB's original scorer and save its per-frame decisions for inspection."""

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np


WASB_SRC = Path("local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
sys.path.insert(0, str(WASB_SRC))
np.Inf = np.inf  # Original 2023 code expects this NumPy alias.

from utils.evaluator import Evaluator  # noqa: E402


calls = []
original_eval = Evaluator.eval_single_frame


def record_eval(self, xy_pred, visi_pred, score_pred, xy_gt, visi_gt):
    result = original_eval(self, xy_pred, visi_pred, score_pred, xy_gt, visi_gt)
    calls.append({
        "pred_xy": [float(v) for v in xy_pred] if visi_pred else None,
        "gt_xy": [float(v) for v in xy_gt] if visi_gt else None,
        "score": float(score_pred) if visi_pred else None,
        "kind": next(name for name in ("tp", "tn", "fp1", "fp2", "fn") if result[name]),
    })
    return result


Evaluator.eval_single_frame = record_eval
runpy.run_path(str(WASB_SRC / "main.py"), run_name="__main__")

# The original runner calls the global and per-clip evaluators once each, in order.
assert calls and len(calls) % 2 == 0, f"Expected paired global and clip scoring calls, got {len(calls)}"
assert calls[::2] == calls[1::2], "Global and clip scoring calls differ"
rows = [dict(frame_index=i, **row) for i, row in enumerate(calls[::2])]
out = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930") / os.getenv(
    "WASB_DIAGNOSTIC_NAME", "diagnostic_id5"
)
out.mkdir(parents=True, exist_ok=True)
(out / "per_frame.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"Saved {len(rows)} per-frame diagnostic decisions to {out / 'per_frame.json'}")
