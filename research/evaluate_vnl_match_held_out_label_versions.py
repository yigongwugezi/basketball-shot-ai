"""Six-match holdout comparison of VNL source CSV and released JSON labels."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
FEAT = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
CLASSES = ("serve", "receive", "set", "spike", "block", "score")
raw = np.load(FEAT)
features = dict(zip(raw["keys"].tolist(), raw["features"]))


def examples(source):
    data = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
    result = []
    for clip in data:
        by_frame = defaultdict(list)
        for event in clip["events"]:
            by_frame[event["frame"]].append(event)
        for frame, events in by_frame.items():
            if len(events) == 1:
                key = f"vnl_1.5/frames_224p/{clip['video']}/{frame:06d}.jpg"
                result.append((clip["video"].split("/")[0], key, CLASSES.index(events[0]["label"])))
    return result


datasets = {name: examples(name) for name in ("csv_train", "train")}
matches = sorted({row[0] for row in datasets["csv_train"]})
assert len(matches) == 6, matches
result = {"protocol": "VNL_MATCH_HELD_OUT_LABEL_VERSION_FREEZE_2026-09-27.md",
          "feature_sha256": hashlib.sha256(FEAT.read_bytes()).hexdigest(), "matches": {}}
for held_out in matches:
    eval_rows = [row for row in datasets["csv_train"] if row[0] == held_out]
    x_eval = np.stack([features[row[1]] for row in eval_rows])
    y_eval = np.array([row[2] for row in eval_rows])
    scores = {}
    correct = {}
    for source in ("csv_train", "train"):
        train_rows = [row for row in datasets[source] if row[0] != held_out]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
        model.fit(np.stack([features[row[1]] for row in train_rows]), np.array([row[2] for row in train_rows]))
        prediction = model.predict(x_eval)
        correct[source] = prediction == y_eval
        scores[source] = {"training_events": len(train_rows),
                          "accuracy": float(accuracy_score(y_eval, prediction)),
                          "macro_f1": float(f1_score(y_eval, prediction, labels=range(6), average="macro", zero_division=0))}
    a, b = correct["csv_train"], correct["train"]
    result["matches"][held_out] = {
        "test_events": len(eval_rows), "scores": scores,
        "paired_correct": {"both": int(np.sum(a & b)), "csv_only": int(np.sum(a & ~b)),
                           "json_only": int(np.sum(~a & b)), "neither": int(np.sum(~a & ~b))}}
    print(held_out, len(eval_rows), scores, flush=True)

result["equal_match_mean"] = {
    source: {metric: float(np.mean([row["scores"][source][metric] for row in result["matches"].values()]))
             for metric in ("accuracy", "macro_f1")}
    for source in ("csv_train", "train")}
result["accuracy_match_signs"] = {
    "csv_better": sum(row["scores"]["csv_train"]["accuracy"] > row["scores"]["train"]["accuracy"]
                      for row in result["matches"].values()),
    "json_better": sum(row["scores"]["csv_train"]["accuracy"] < row["scores"]["train"]["accuracy"]
                       for row in result["matches"].values()),
    "tie": sum(row["scores"]["csv_train"]["accuracy"] == row["scores"]["train"]["accuracy"]
               for row in result["matches"].values())}
out = ROOT / "vnl_match_held_out_label_version_pilot_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("equal_match_mean", result["equal_match_mean"], "signs", result["accuracy_match_signs"], flush=True)
