"""Score frozen visual class predictions with oracle time/location as a diagnostic."""

import contextlib
import copy
import importlib.util
import io
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
LABELS = ("serve", "receive", "set", "spike", "block", "score")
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


def class_aware_spatial(gold, prediction):
    truth_by_label = score.parse_ground_truth(score.scale_xy(copy.deepcopy(gold), 224))
    prepared = score.non_max_suppression_events(
        score.scale_xy(score.filter_events_by_score(copy.deepcopy(prediction), 0.25), 224), 3
    )
    values = [
        score.compute_average_precision_with_locations(
            score.get_predictions(prepared, label=label), {label: truth_by_label[label]},
            tolerance_t=tol_t, tolerance_p=tol_p
        )
        for tol_t in (0, 1, 2, 4)
        for tol_p in (2, 4, 6)
        for label in sorted(truth_by_label)
    ]
    return round(float(np.mean(values)), 6)

test = json.loads((ROOT / "vnl_public_test.json").read_text(encoding="utf-8"))
all_rows = json.loads((ROOT / "vnl_public_all.json").read_text(encoding="utf-8"))
test_ids = {row["video"] for row in test}
all_test = [row for row in all_rows if row["video"] in test_ids]
assert len(test) == len(all_test) == 115

source_events = []
for row in test:
    groups = defaultdict(list)
    for event in row["events"]:
        groups[event["frame"]].append(event)
    for events in groups.values():
        if len(events) == 1:
            source_events.append((row["video"], events[0]))

result = {"protocol": "VNL_CONDITIONAL_MODEL_SCORE_FREEZE_2026-09-27.md", "events": len(source_events), "models": {}}
for algorithm, filename in (
    ("linear", "vnl_event_frame_label_version_pilot_2026-09-27.json"),
    ("rbf", "vnl_event_frame_label_version_rbf_pilot_2026-09-27.json"),
):
    pilot = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    result["models"][algorithm] = {}
    for source in ("csv_train", "train"):
        predictions = pilot["models"][source]["test"]["prediction"]
        assert len(predictions) == len(source_events)
        by_video = {row["video"]: {"video": row["video"], "events": []} for row in test}
        for (video, event), category in zip(source_events, predictions):
            by_video[video]["events"].append({
                "frame": event["frame"], "label": LABELS[category], "xy": event["xy"], "score": 1.0
            })
        original = list(by_video.values())
        rotated = json.loads(json.dumps(original))
        for row in rotated:
            for event in row["events"]:
                event["label"] = LABELS[(LABELS.index(event["label"]) + 1) % len(LABELS)]
        outputs = {}
        for gold_name, gold in (("test", test), ("all_test", all_test)):
            for prediction_name, prediction in (("model", original), ("cycled_class", rotated)):
                with contextlib.redirect_stdout(io.StringIO()):
                    temporal, spatial = score.compute_mAPs_with_locations(gold, prediction)
                outputs[f"{prediction_name}_vs_{gold_name}"] = {
                    "temporal_mean": round(float(np.mean(temporal)), 6),
                    "spatial_mean": round(float(np.mean(spatial)), 6),
                    "diagnostic_class_aware_spatial_mean": class_aware_spatial(gold, prediction),
                }
        assert all(outputs[f"model_vs_{g}"]["spatial_mean"] == outputs[f"cycled_class_vs_{g}"]["spatial_mean"] for g in ("test", "all_test"))
        result["models"][algorithm][source] = outputs
        print(algorithm, source, outputs, flush=True)

out = ROOT / "vnl_conditional_model_score_probe_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("saved", out)
