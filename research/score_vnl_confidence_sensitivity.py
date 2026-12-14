"""Use frozen logistic class probabilities in the VNL oracle-time/xy score probe."""

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

with contextlib.redirect_stdout(io.StringIO()):
    import score_vnl_conditional_models as base

ROOT = Path(__file__).parent
raw = np.load(ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz")
features = dict(zip(raw["keys"].tolist(), raw["features"]))


def training(source):
    clips = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
    rows = []
    for clip in clips:
        groups = defaultdict(list)
        for event in clip["events"]:
            groups[event["frame"]].append(event)
        for frame, events in groups.items():
            if len(events) == 1:
                key = f"vnl_1.5/frames_224p/{clip['video']}/{frame:06d}.jpg"
                rows.append((features[key], base.LABELS.index(events[0]["label"])))
    return rows


result = {"protocol": "VNL_CONFIDENCE_SCORE_SENSITIVITY_FREEZE_2026-09-27.md", "models": {}}
test_features = np.stack([
    features[f"vnl_1.5/frames_224p/{video}/{event['frame']:06d}.jpg"]
    for video, event in base.source_events
])
prior = json.loads((ROOT / "vnl_event_frame_label_version_pilot_2026-09-27.json").read_text(encoding="utf-8"))
for source in ("csv_train", "train"):
    rows = training(source)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
    model.fit(np.stack([r[0] for r in rows]), np.array([r[1] for r in rows]))
    classes = model.predict(test_features)
    assert classes.tolist() == prior["models"][source]["test"]["prediction"]
    confidence = model.predict_proba(test_features).max(axis=1)
    prediction = {row["video"]: {"video": row["video"], "events": []} for row in base.test}
    for (video, event), category, conf in zip(base.source_events, classes, confidence):
        prediction[video]["events"].append({"frame": event["frame"], "xy": event["xy"],
                                            "label": base.LABELS[int(category)], "score": float(conf)})
    original = list(prediction.values())
    cycled = json.loads(json.dumps(original))
    for row in cycled:
        for event in row["events"]:
            event["label"] = base.LABELS[(base.LABELS.index(event["label"]) + 1) % 6]
    scores = {}
    for gold_name, gold in (("test", base.test), ("all_test", base.all_test)):
        for pred_name, pred in (("model", original), ("cycled_class", cycled)):
            with contextlib.redirect_stdout(io.StringIO()):
                temporal, spatial = base.score.compute_mAPs_with_locations(gold, pred)
            scores[f"{pred_name}_vs_{gold_name}"] = {
                "temporal_mean": float(np.mean(temporal)), "spatial_mean": float(np.mean(spatial)),
                "diagnostic_class_aware_spatial_mean": base.class_aware_spatial(gold, pred)}
        assert (scores[f"model_vs_{gold_name}"]["spatial_mean"]
                == scores[f"cycled_class_vs_{gold_name}"]["spatial_mean"])
    result["models"][source] = {
        "test_events": len(confidence), "below_author_fg_threshold": int(np.sum(confidence < 0.25)),
        "confidence_min": float(np.min(confidence)), "confidence_median": float(np.median(confidence)),
        "scores": scores}
    print(source, result["models"][source], flush=True)

out = ROOT / "vnl_confidence_score_sensitivity_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("saved", out)
