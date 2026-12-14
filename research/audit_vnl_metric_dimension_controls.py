"""Identify which event dimensions the published VNL scorer actually observes."""

import contextlib
import copy
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
tabulate = types.ModuleType("tabulate")
tabulate.tabulate = lambda rows, **kwargs: str(rows)
sys.modules["tabulate"] = tabulate
matplotlib = types.ModuleType("matplotlib")
matplotlib.pyplot = types.ModuleType("matplotlib.pyplot")
sys.modules["matplotlib"] = matplotlib
sys.modules["matplotlib.pyplot"] = matplotlib.pyplot
spec = importlib.util.spec_from_file_location("vnl_author_score_2025", ROOT / "vnl_author_score_2025.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)

gold = json.loads((ROOT / "vnl_public_test.json").read_text(encoding="utf-8"))
labels = ("serve", "receive", "set", "spike", "block", "score")
rotate = dict(zip(labels, labels[1:] + labels[:1]))


def make_pred(transform):
    rows = copy.deepcopy(gold)
    for row in rows:
        for event in row["events"]:
            transform(event)
            event["score"] = 1.0
    return rows


def shift_x(event):
    event["xy"][0] += 20 / 224


def shift_time(event):
    event["frame"] += 10


def swap_class(event):
    event["label"] = rotate[event["label"]]


controls = {
    "identity": make_pred(lambda e: None),
    "class_cycle": make_pred(swap_class),
    "x_plus_20px": make_pred(shift_x),
    "frame_plus_10": make_pred(shift_time),
}
result = {}
for name, predictions in controls.items():
    with contextlib.redirect_stdout(io.StringIO()):
        temporal, spatial = score.compute_mAPs_with_locations(gold, predictions)
    result[name] = {
        "temporal_mean": round(float(np.mean(temporal)), 6),
        "spatial_mean": round(float(np.mean(spatial)), 6),
    }
    print(name, result[name])

out = ROOT / "vnl_public_metric_dimension_controls_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("saved", out)
