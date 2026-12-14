"""Use the VNL author's evaluator to measure released gold-version disagreement."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np

root = Path(__file__).parent
source = Path(os.environ["VNL_SPOT_SCORE_PY"])
spec = importlib.util.spec_from_file_location("vnl_author_score", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
test = json.loads((root / "vnl_public_test.json").read_text(encoding="utf-8"))
all_rows = json.loads((root / "vnl_public_all.json").read_text(encoding="utf-8"))
test_ids = {row["video"] for row in test}
all_test = [row for row in all_rows if row["video"] in test_ids]
assert len(test) == len(all_test) == 115


def as_predictions(rows):
    return [
        {
            "video": row["video"],
            "events": [{"frame": e["frame"], "label": e["label"], "xy": e["xy"], "score": 1.0} for e in row["events"]],
        }
        for row in rows
    ]


result = {"author_score_py_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "pairs": {}}
for gold_name, gold in (("test", test), ("all_test", all_test)):
    for pred_name, pred in (("test", test), ("all_test", all_test)):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            temporal, spatial = module.compute_mAPs_with_locations(gold, as_predictions(pred))
        key = f"{pred_name}_pred_vs_{gold_name}_gold"
        result["pairs"][key] = {
            "temporal_mAP_0_1_2_4": [round(float(x), 6) for x in temporal],
            "spatial_mAP_all_12_cells": [round(float(x), 6) for x in spatial],
            "temporal_mean": round(float(np.mean(temporal)), 6),
            "spatial_mean": round(float(np.mean(spatial)), 6),
            "author_stdout": output.getvalue(),
        }
        print(key, "temporal", result["pairs"][key]["temporal_mean"], "spatial", result["pairs"][key]["spatial_mean"])
labels = ("serve", "receive", "set", "spike", "block", "score")
mapping = dict(zip(labels, labels[1:] + labels[:1]))
permuted = as_predictions(test)
for row in permuted:
    for event in row["events"]:
        event["label"] = mapping[event["label"]]
output = io.StringIO()
with contextlib.redirect_stdout(output):
    temporal, spatial = module.compute_mAPs_with_locations(test, permuted)
result["permuted_class_control"] = {
    "mapping": mapping,
    "temporal_mean": round(float(np.mean(temporal)), 6),
    "spatial_mean": round(float(np.mean(spatial)), 6),
    "author_stdout": output.getvalue(),
}
print("permuted_class_vs_test_gold", result["permuted_class_control"]["temporal_mean"], result["permuted_class_control"]["spatial_mean"])
out = root / "vnl_official_score_gold_version_ceilings_2026-09-27.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(out)
