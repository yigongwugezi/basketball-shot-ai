"""Run the authors' frozen endpoint WASB evaluator on public game 22."""

import importlib
import json
import os
import runpy
import sys
import types
from pathlib import Path

import numpy as np


repo = Path(
    r"local/research/BLURBALL_AUDIT_20261004/code"
    r"\blurball-2f0f5496f7ba4b5b1a36790749935121b2ce972d"
)
threshold = sys.argv[1] if len(sys.argv) > 1 else "0.5"
game = sys.argv[2] if len(sys.argv) > 2 else "22"
assert game in {"22", "23", "24", "25"}
tmp = Path(r"local/workspace/research_tmp") / f"BLURBALL_GAME{game}"
sys.path[:0] = [
    str(Path(r"local/workspace/research_tmp/blurball_deps")),
    str(repo / "src"),
]
# The upstream eval entry point imports its training runner, which imports wandb.
# Evaluation never calls wandb; omit this optional training integration here.
sys.modules["wandb"] = types.ModuleType("wandb")
# Upstream tracker uses the alias removed by NumPy 2; same infinity value.
np.Inf = np.inf
eval_module = importlib.import_module("runners.eval")
original_inference = eval_module.inference_video
captured = {}


def capture_inference(*args, **kwargs):
    gt = kwargs["gt"]
    evaluator = kwargs["evaluator_all"]
    original_eval = evaluator.eval_single_frame
    rows = []

    def record(xy_pred, visi_pred, score_pred, xy_gt, visi_gt):
        rows.append(
            {
                "pred_xy": [float(v) for v in xy_pred],
                "pred_vis": int(visi_pred),
                "pred_score": float(score_pred),
                "gt_xy": [float(v) for v in xy_gt],
                "gt_vis": int(visi_gt),
            }
        )
        return original_eval(xy_pred, visi_pred, score_pred, xy_gt, visi_gt)

    evaluator.eval_single_frame = record
    try:
        result = original_inference(*args, **kwargs)
    finally:
        evaluator.eval_single_frame = original_eval
    assert len(rows) == len(gt) // 3 * 3
    for (path, center), row in zip(gt.items(), rows):
        assert row["gt_xy"] == list(center.xy)
        assert row["gt_vis"] == int(center.is_visible)
        row["frame_path"] = str(path)
    clip = Path(next(iter(gt))).parent.name
    captured[clip] = rows
    (tmp / f"wasb_endpoint_thr{threshold.replace('.', '')}_pred.json").write_text(
        json.dumps(captured), encoding="utf-8"
    )
    return result


eval_module.inference_video = capture_inference
sys.argv = [
    str(repo / "src" / "main.py"),
    "--config-name=eval",
    f"WASB_ROOT={tmp.as_posix()}",
    f"dataset.root_dir={(tmp / 'matches').as_posix()}",
    f"dataset.train.matches=['{game}']",  # Dataset constructor scans both splits.
    f"dataset.test.matches=['{game}']",
    "detector.model_path=local/research/BLURBALL_AUDIT_20261004/weights/wasb_endpoint_best",
    f"detector.postprocessor.score_threshold={threshold}",
    "dataloader.sampler.inference_video_batch_size=1",
    "dataloader.inference_video_num_workers=0",
]
os.chdir(repo)
runpy.run_path(str(repo / "src" / "main.py"), run_name="__main__")
