"""Compare pre-frozen center/context VNL classifiers across annotation versions."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
CLASSES = ("serve", "receive", "set", "spike", "block", "score")
CENTER = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
NEIGHBOR = ROOT / "vnl_context_neighbor_features_2026-09-27.npz"
center_raw = np.load(CENTER)
neighbor_raw = np.load(NEIGHBOR)
center = dict(zip(center_raw["keys"].tolist(), center_raw["features"]))
neighbor = dict(zip(neighbor_raw["keys"].tolist(), neighbor_raw["features"]))


def examples(source):
    clips = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
    rows = []
    excluded_multi = excluded_context = 0
    for clip in clips:
        groups = defaultdict(list)
        for event in clip["events"]:
            groups[event["frame"]].append(event)
        for frame, events in groups.items():
            if len(events) != 1:
                excluded_multi += len(events)
                continue
            if source in ("csv_train", "train") and hashlib.sha256(
                f"{clip['video']}:{frame}".encode()
            ).digest()[0] % 3:
                continue
            prefix = f"vnl_1.5/frames_224p/{clip['video']}/"
            keys = [prefix + f"{frame + delta:06d}.jpg" for delta in (-2, 0, 2)]
            if keys[0] not in neighbor or keys[1] not in center or keys[2] not in neighbor:
                excluded_context += 1
                continue
            rows.append((clip["video"].split("/")[0], keys, CLASSES.index(events[0]["label"])))
    return rows, {"multi_event": excluded_multi, "missing_context": excluded_context}


datasets = {}
excluded = {}
sample_counts = {}
for source in ("csv_train", "train", "val", "test"):
    datasets[source], excluded[source] = examples(source)
    sample_counts[source] = {
        match: {CLASSES[i]: count for i, count in sorted(Counter(row[2] for row in datasets[source]
                if row[0] == match).items())}
        for match in sorted({row[0] for row in datasets[source]})
    }
    print(source, len(datasets[source]), excluded[source], flush=True)


def vector(row, mode):
    keys = row[1]
    return center[keys[1]] if mode == "center" else np.concatenate(
        (neighbor[keys[0]], center[keys[1]], neighbor[keys[2]]))


def scores(rows, prediction):
    truth = np.array([row[2] for row in rows])
    return {"events": len(rows), "accuracy": float(accuracy_score(truth, prediction)),
            "macro_f1": float(f1_score(truth, prediction, labels=range(6), average="macro", zero_division=0))}


def fit(rows, mode):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
    model.fit(np.stack([vector(row, mode) for row in rows]), np.array([row[2] for row in rows]))
    return model


def predict(model, rows, mode):
    return model.predict(np.stack([vector(row, mode) for row in rows]))


def paired(rows, a, b):
    truth = np.array([row[2] for row in rows])
    ac, bc = a == truth, b == truth
    return {"both": int(np.sum(ac & bc)), "csv_only": int(np.sum(ac & ~bc)),
            "json_only": int(np.sum(~ac & bc)), "neither": int(np.sum(~ac & ~bc))}


result = {
    "protocol": "VNL_THREE_FRAME_CONTEXT_FREEZE_2026-09-27.md",
    "center_sha256": hashlib.sha256(CENTER.read_bytes()).hexdigest(),
    "neighbor_sha256": hashlib.sha256(NEIGHBOR.read_bytes()).hexdigest(),
    "excluded": excluded,
    "sample_counts_by_match_class": sample_counts,
    "official_split": {}, "leave_one_match_out": {},
}
for mode in ("center", "context"):
    result["official_split"][mode] = {}
    models = {source: fit(datasets[source], mode) for source in ("csv_train", "train")}
    for split in ("val", "test"):
        rows = datasets[split]
        predictions = {source: predict(model, rows, mode) for source, model in models.items()}
        result["official_split"][mode][split] = {
            "scores": {source: scores(rows, pred) for source, pred in predictions.items()},
            "paired": paired(rows, predictions["csv_train"], predictions["train"]),
            "event_keys": [row[1][1] for row in rows],
            "truth": [row[2] for row in rows],
            "prediction": {source: pred.tolist() for source, pred in predictions.items()},
        }
        print(mode, split, result["official_split"][mode][split], flush=True)
    matches = sorted({row[0] for row in datasets["csv_train"]})
    assert len(matches) == 6, matches
    result["leave_one_match_out"][mode] = {}
    for match in matches:
        rows = [row for row in datasets["csv_train"] if row[0] == match]
        predictions = {}
        for source in ("csv_train", "train"):
            training = [row for row in datasets[source] if row[0] != match]
            predictions[source] = predict(fit(training, mode), rows, mode)
        result["leave_one_match_out"][mode][match] = {
            "scores": {source: scores(rows, pred) for source, pred in predictions.items()},
            "paired": paired(rows, predictions["csv_train"], predictions["train"]),
            "event_keys": [row[1][1] for row in rows],
            "truth": [row[2] for row in rows],
            "prediction": {source: pred.tolist() for source, pred in predictions.items()},
        }
        print(mode, match, result["leave_one_match_out"][mode][match], flush=True)
    result["leave_one_match_out"][mode]["equal_match_mean"] = {
        source: {metric: float(np.mean([result["leave_one_match_out"][mode][m]["scores"][source][metric]
                                         for m in matches]))
                 for metric in ("accuracy", "macro_f1")}
        for source in ("csv_train", "train")
    }
    print(mode, "equal_match_mean", result["leave_one_match_out"][mode]["equal_match_mean"], flush=True)

out = ROOT / "vnl_three_frame_context_version_pilot_2026-09-27.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("saved", out, hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)
