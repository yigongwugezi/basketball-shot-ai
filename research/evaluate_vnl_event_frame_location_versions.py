"""Frozen ResNet-18/Ridge event-frame location regression across VNL label versions."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
FEATURES = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
raw = np.load(FEATURES)
features = dict(zip(raw["keys"].tolist(), raw["features"]))


def examples(source):
    clips = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
    rows = []
    for clip in clips:
        groups = defaultdict(list)
        for event in clip["events"]:
            groups[event["frame"]].append(event)
        for frame, events in groups.items():
            if len(events) == 1:
                key = f"vnl_1.5/frames_224p/{clip['video']}/{frame:06d}.jpg"
                rows.append((key, events[0]["xy"]))
    return rows


data = {name: examples(name) for name in ("csv_train", "train", "val", "test")}
result = {"protocol": "VNL_EVENT_FRAME_LOCATION_FREEZE_2026-09-27.md",
          "feature_sha256": hashlib.sha256(FEATURES.read_bytes()).hexdigest(), "models": {}}
errors = {}
for source in ("csv_train", "train"):
    rows = data[source]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(np.stack([features[key] for key, _ in rows]), np.array([xy for _, xy in rows]))
    result["models"][source] = {"train_events": len(rows)}
    for split in ("val", "test"):
        test_rows = data[split]
        prediction = model.predict(np.stack([features[key] for key, _ in test_rows]))
        truth = np.array([xy for _, xy in test_rows])
        error = np.linalg.norm((prediction - truth) * 224, axis=1)
        errors[(source, split)] = error
        result["models"][source][split] = {
            "events": len(test_rows), "mean_ade_px": float(np.mean(error)),
            "median_ade_px": float(np.median(error)), "hit_at_6_px": float(np.mean(error <= 6)),
        }
        print(source, split, result["models"][source][split], flush=True)

for split in ("val", "test"):
    a, b = errors[("csv_train", split)], errors[("train", split)]
    result[f"{split}_paired_error"] = {
        "csv_lower": int(np.sum(a < b)), "json_lower": int(np.sum(b < a)), "ties": int(np.sum(a == b))}

out = ROOT / "vnl_event_frame_location_version_pilot_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("saved", out)
