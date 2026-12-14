"""Frozen one-frame visual classifier on VNL CSV vs released JSON training labels."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent
FEATURES = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
LABELS = ("serve", "receive", "set", "spike", "block", "score")


def examples(source, features):
    rows = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
    samples = []
    excluded = 0
    for row in rows:
        groups = defaultdict(list)
        for event in row["events"]:
            groups[event["frame"]].append(event)
        for frame, events in groups.items():
            if len(events) > 1:
                excluded += len(events)
                continue
            key = f"vnl_1.5/frames_224p/{row['video']}/{frame:06d}.jpg"
            samples.append((row["video"], frame, events[0]["label"], features[key]))
    return samples, excluded


def evaluate(model, rows):
    truth = np.array([LABELS.index(r[2]) for r in rows])
    pred = model.predict(np.stack([r[3] for r in rows]))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=range(len(LABELS)), zero_division=0
    )
    return {
        "events": len(rows),
        "clips": len({r[0] for r in rows}),
        "matches": len({r[0].split("/")[0] for r in rows}),
        "accuracy": round(float(accuracy_score(truth, pred)), 6),
        "macro_f1": round(float(f1_score(truth, pred, labels=range(len(LABELS)), average="macro", zero_division=0)), 6),
        "support": dict(zip(LABELS, map(int, support))),
        "per_class_f1": dict(zip(LABELS, [round(float(x), 6) for x in f1])),
        "confusion_matrix": confusion_matrix(truth, pred, labels=range(len(LABELS))).tolist(),
        "prediction": pred.tolist(),
        "truth": truth.tolist(),
        "videos": [r[0] for r in rows],
    }


raw = np.load(FEATURES)
features = dict(zip(raw["keys"].tolist(), raw["features"]))
datasets = {}
excluded = {}
for name in ("csv_train", "train", "val", "test"):
    datasets[name], excluded[name] = examples(name, features)
    print(name, "samples", len(datasets[name]), "excluded", excluded[name], flush=True)

result = {
    "protocol": "VNL_EVENT_FRAME_CLASSIFIER_FREEZE_2026-09-27.md",
    "feature_sha256": hashlib.sha256(FEATURES.read_bytes()).hexdigest(),
    "labels": LABELS,
    "excluded_multievent_rows": excluded,
    "models": {},
}
for source in ("csv_train", "train"):
    rows = datasets[source]
    x = np.stack([r[3] for r in rows])
    y = np.array([LABELS.index(r[2]) for r in rows])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
    model.fit(x, y)
    result["models"][source] = {
        "train_events": len(rows),
        "train_class_counts": dict(Counter(r[2] for r in rows)),
        "val": evaluate(model, datasets["val"]),
        "test": evaluate(model, datasets["test"]),
    }
    print(source, "val", result["models"][source]["val"]["accuracy"], result["models"][source]["val"]["macro_f1"],
          "test", result["models"][source]["test"]["accuracy"], result["models"][source]["test"]["macro_f1"], flush=True)

for split in ("val", "test"):
    a = result["models"]["csv_train"][split]
    b = result["models"]["train"][split]
    correct_a = np.array(a["prediction"]) == np.array(a["truth"])
    correct_b = np.array(b["prediction"]) == np.array(b["truth"])
    result[f"{split}_paired_correct"] = {
        "both": int(np.sum(correct_a & correct_b)),
        "csv_only": int(np.sum(correct_a & ~correct_b)),
        "json_only": int(np.sum(~correct_a & correct_b)),
        "neither": int(np.sum(~correct_a & ~correct_b)),
    }

out = ROOT / "vnl_event_frame_label_version_pilot_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("saved", out)

# Separately frozen second classifier: VNL_SECOND_CLASSIFIER_FREEZE_2026-09-27.md.
rbf = {
    "protocol": "VNL_SECOND_CLASSIFIER_FREEZE_2026-09-27.md",
    "feature_sha256": result["feature_sha256"],
    "labels": LABELS,
    "excluded_multievent_rows": excluded,
    "models": {},
}
for source in ("csv_train", "train"):
    rows = datasets[source]
    model = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"))
    model.fit(np.stack([r[3] for r in rows]), np.array([LABELS.index(r[2]) for r in rows]))
    rbf["models"][source] = {
        "train_events": len(rows),
        "train_class_counts": dict(Counter(r[2] for r in rows)),
        "val": evaluate(model, datasets["val"]),
        "test": evaluate(model, datasets["test"]),
    }
    print("rbf", source, "val", rbf["models"][source]["val"]["accuracy"],
          rbf["models"][source]["val"]["macro_f1"], "test",
          rbf["models"][source]["test"]["accuracy"],
          rbf["models"][source]["test"]["macro_f1"], flush=True)
for split in ("val", "test"):
    a = rbf["models"]["csv_train"][split]
    b = rbf["models"]["train"][split]
    correct_a = np.array(a["prediction"]) == np.array(a["truth"])
    correct_b = np.array(b["prediction"]) == np.array(b["truth"])
    rbf[f"{split}_paired_correct"] = {
        "both": int(np.sum(correct_a & correct_b)),
        "csv_only": int(np.sum(correct_a & ~correct_b)),
        "json_only": int(np.sum(~correct_a & correct_b)),
        "neither": int(np.sum(~correct_a & ~correct_b)),
    }
rbf_out = ROOT / "vnl_event_frame_label_version_rbf_pilot_2026-09-27.json"
rbf_out.write_text(json.dumps(rbf, indent=2), encoding="utf-8")
print("saved", rbf_out)
