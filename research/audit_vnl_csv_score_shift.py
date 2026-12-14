"""Score VNL paper-count CSV labels against released JSON using the author's 2025 scorer."""

import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SCORE_PATH = ROOT / "vnl_author_score_2025.py"

# Author code imports plotting/table packages even when compute_mAPs_with_locations
# is called without plotting; provide inert shims for those unused imports.
tabulate_module = types.ModuleType("tabulate")
tabulate_module.tabulate = lambda rows, **kwargs: str(rows)
sys.modules["tabulate"] = tabulate_module
matplotlib_module = types.ModuleType("matplotlib")
pyplot_module = types.ModuleType("matplotlib.pyplot")
matplotlib_module.pyplot = pyplot_module
sys.modules["matplotlib"] = matplotlib_module
sys.modules["matplotlib.pyplot"] = pyplot_module

spec = importlib.util.spec_from_file_location("vnl_author_score_2025", SCORE_PATH)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def predictions(rows):
    return [
        {
            "video": row["video"],
            "events": [
                {"frame": e["frame"], "label": e["label"], "xy": e["xy"], "score": 1.0}
                for e in row["events"]
            ],
        }
        for row in rows
    ]


result = {"scorer_sha256": hashlib.sha256(SCORE_PATH.read_bytes()).hexdigest(), "pairs": {}}
for split in ("train", "val", "test"):
    source = json.loads((ROOT / f"vnl_public_csv_{split}.json").read_text(encoding="utf-8"))
    released = json.loads((ROOT / f"vnl_public_{split}.json").read_text(encoding="utf-8"))
    assert [x["video"] for x in source] == [x["video"] for x in released]
    for pred_name, pred in (("csv", source), ("json", released)):
        for gold_name, gold in (("csv", source), ("json", released)):
            with contextlib.redirect_stdout(io.StringIO()):
                temporal, spatial = score.compute_mAPs_with_locations(gold, predictions(pred))
            key = f"{split}_{pred_name}_pred_vs_{gold_name}_gold"
            result["pairs"][key] = {
                "temporal_mean": round(float(np.mean(temporal)), 6),
                "spatial_mean": round(float(np.mean(spatial)), 6),
                "temporal_tolerances": [round(float(x), 6) for x in temporal],
                "spatial_tolerances": [round(float(x), 6) for x in spatial],
            }
            print(key, result["pairs"][key]["temporal_mean"], result["pairs"][key]["spatial_mean"], flush=True)

source_train = json.loads((ROOT / "vnl_public_csv_train.json").read_text(encoding="utf-8"))
json_train = json.loads((ROOT / "vnl_public_train.json").read_text(encoding="utf-8"))
result["train_by_match"] = {}
for match in sorted({row["video"].split("/")[0] for row in source_train}):
    source_rows = [r for r in source_train if r["video"].split("/")[0] == match]
    json_rows = [r for r in json_train if r["video"].split("/")[0] == match]
    with contextlib.redirect_stdout(io.StringIO()):
        temporal, spatial = score.compute_mAPs_with_locations(json_rows, predictions(source_rows))
    result["train_by_match"][match] = {
        "clips": len(source_rows),
        "csv_events": sum(len(r["events"]) for r in source_rows),
        "json_events": sum(len(r["events"]) for r in json_rows),
        "csv_pred_vs_json_gold_temporal_mean": round(float(np.mean(temporal)), 6),
        "csv_pred_vs_json_gold_spatial_mean": round(float(np.mean(spatial)), 6),
    }
    print(match, result["train_by_match"][match], flush=True)

out = ROOT / "vnl_public_csv_json_score_shift_2026-09-27.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved", out)
