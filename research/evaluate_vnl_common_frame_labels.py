"""Same-image VNL label-revision ablation; protocol in VNL_COMMON_FRAME_LABEL_ONLY_FREEZE_2026-09-27.md."""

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
LABELS = ("serve", "receive", "set", "spike", "block", "score")


def load_events(name, features):
    rows = json.loads((ROOT / f"vnl_public_{name}.json").read_text(encoding="utf-8"))
    out = {}
    for row in rows:
        by_frame = defaultdict(list)
        for event in row["events"]:
            by_frame[event["frame"]].append(event["label"])
        for frame, labels in by_frame.items():
            if len(labels) == 1:
                key = (row["video"], frame)
                image_key = f"vnl_1.5/frames_224p/{row['video']}/{frame:06d}.jpg"
                out[key] = (labels[0], features[image_key])
    return out


def fit(keys, source):
    x = np.stack([source[k][1] for k in keys])
    y = [LABELS.index(source[k][0]) for k in keys]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500, random_state=42))
    model.fit(x, y)
    return model


def score(model, keys, truth):
    actual = [LABELS.index(truth[k][0]) for k in keys]
    predicted = model.predict(np.stack([truth[k][1] for k in keys])).tolist()
    return {
        "n": len(keys),
        "accuracy": round(float(accuracy_score(actual, predicted)), 6),
        "macro_f1": round(float(f1_score(actual, predicted, labels=range(len(LABELS)), average="macro", zero_division=0)), 6),
        "correct_keys": [list(k) for k, a, p in zip(keys, actual, predicted) if a == p],
        "predicted": predicted,
    }


def paired(a, b):
    x, y = set(map(tuple, a["correct_keys"])), set(map(tuple, b["correct_keys"]))
    return {"both": len(x & y), "csv_only": len(x - y), "json_only": len(y - x), "neither": a["n"] - len(x | y)}


def main():
    feature_file = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
    with np.load(feature_file) as raw:
        features = dict(zip(raw["keys"].tolist(), raw["features"]))
    datasets = {name: load_events(name, features) for name in ("csv_train", "train", "val", "test")}
    csv, released = datasets["csv_train"], datasets["train"]
    common = sorted(csv.keys() & released.keys())
    assert common and all(np.array_equal(csv[k][1], released[k][1]) for k in common)
    match = lambda k: k[0].split("/")[0]
    changes = [k for k in common if csv[k][0] != released[k][0]]
    report = {
        "protocol": "VNL_COMMON_FRAME_LABEL_ONLY_FREEZE_2026-09-27.md",
        "feature_sha256": hashlib.sha256(feature_file.read_bytes()).hexdigest(),
        "common_training_keys": len(common),
        "changed_class_keys": len(changes),
        "same_class_keys": len(common) - len(changes),
        "train_match_counts": dict(Counter(match(k) for k in common)),
        "train_changed_class_by_match": dict(Counter(match(k) for k in changes)),
        "official": {},
        "leave_one_match_out": {},
    }
    models = {name: fit(common, data) for name, data in (("csv", csv), ("json", released))}
    for split in ("val", "test"):
        keys = sorted(datasets[split])
        results = {name: score(model, keys, datasets[split]) for name, model in models.items()}
        report["official"][split] = {**results, "paired": paired(results["csv"], results["json"])}
    for held_out in sorted({match(k) for k in common}):
        train = [k for k in common if match(k) != held_out]
        test = [k for k in common if match(k) == held_out]
        results = {name: score(fit(train, data), test, csv) for name, data in (("csv", csv), ("json", released))}
        report["leave_one_match_out"][held_out] = {**results, "paired": paired(results["csv"], results["json"])}
    out = ROOT / "vnl_common_frame_label_only_2026-09-27.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("common", len(common), "changed", len(changes))
    for split, row in report["official"].items():
        print(split, {name: (row[name]["accuracy"], row[name]["macro_f1"]) for name in ("csv", "json")}, row["paired"])
    for match_name, row in report["leave_one_match_out"].items():
        print(match_name, {name: row[name]["accuracy"] for name in ("csv", "json")}, row["paired"])
    print("saved", out)


if __name__ == "__main__":
    main()
