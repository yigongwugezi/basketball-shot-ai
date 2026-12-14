"""Paired public VNL label-version trial with full-frame temporal spotting."""

import copy
import hashlib
import json
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


sys.modules["tabulate"] = types.SimpleNamespace(tabulate=lambda rows, **_: str(rows))
import vnl_author_score_2025 as author_score  # noqa: E402


ROOT = Path(__file__).parent
FEATURES = Path(r"local/data/public_data/VNL-STES/resnet18_full_frame_features")
OUT = ROOT / "vnl_full_frame_light_spotter_2026-09-28.json"
LABELS = ("background", "serve", "receive", "set", "spike", "block", "score")


def load(split):
    return json.loads((ROOT / f"vnl_public_{split}.json").read_text(encoding="utf-8"))


def windows(features, indices):
    indices = np.asarray(indices)
    return np.concatenate([features[np.clip(indices + d, 0, len(features) - 1)] for d in (-2, 0, 2)], axis=1)


def event_map(row):
    result = defaultdict(set)
    for event in row["events"]:
        assert event["label"] in LABELS[1:]
        result[int(event["frame"])].add(event["label"])
    return result


def training_set(excluded_match=None):
    csv = {row["video"]: row for row in load("csv_train")}
    published = {row["video"]: row for row in load("train")}
    assert csv.keys() == published.keys()
    arrays, labels_csv, labels_json = [], [], []
    excluded = 0
    for video in sorted(csv):
        if video.split("/", 1)[0] == excluded_match:
            continue
        a, b = csv[video], published[video]
        assert a["num_frames"] == b["num_frames"]
        vectors = np.load(FEATURES / f"{video}.npy", mmap_mode="r")
        assert vectors.shape == (a["num_frames"], 512)
        ea, eb = event_map(a), event_map(b)
        union = set(ea) | set(eb)
        chosen = [frame for frame in range(len(vectors))
                  if frame in union or hashlib.sha256(f"{video}:{frame}".encode()).digest()[0] % 8 == 0]
        valid = [frame for frame in chosen if len(ea[frame]) <= 1 and len(eb[frame]) <= 1]
        excluded += len(chosen) - len(valid)
        arrays.append(windows(vectors, valid))
        labels_csv.extend(LABELS.index(next(iter(ea[frame]))) if ea[frame] else 0 for frame in valid)
        labels_json.extend(LABELS.index(next(iter(eb[frame]))) if eb[frame] else 0 for frame in valid)
    x = np.concatenate(arrays).astype(np.float32)
    y_csv, y_json = np.asarray(labels_csv), np.asarray(labels_json)
    assert len(x) == len(y_csv) == len(y_json) and np.isfinite(x).all()
    return x, y_csv, y_json, excluded


def predict_split(model, truth):
    predictions = []
    for row in truth:
        vectors = np.load(FEATURES / f"{row['video']}.npy", mmap_mode="r")
        assert len(vectors) == row["num_frames"]
        probability = model.predict_proba(windows(vectors, np.arange(len(vectors))))
        top = np.argmax(probability, axis=1)
        events = [{"frame": int(t), "label": LABELS[int(top[t])], "score": float(probability[t, top[t]])}
                  for t in range(len(vectors)) if top[t] != 0 and probability[t, top[t]] >= 0.25]
        predictions.append({"video": row["video"], "events": events, "fps": row.get("fps", 25)})
    author_score.non_max_suppression_events(predictions, 3)
    return predictions


def main():
    assert windows(np.arange(5, dtype=float).reshape(5, 1), [0, 2, 4]).tolist() == [[0, 0, 2], [0, 2, 4], [2, 4, 4]]
    start = time.monotonic()
    x, yc, yj, excluded = training_set()
    print("train", x.shape, "CSV", Counter(yc), "JSON", Counter(yj), "excluded", excluded, flush=True)
    result = {"protocol": "VNL_FULL_FRAME_LIGHT_SPOTTER_FREEZE_2026-09-28.md",
              "train_shape": list(x.shape), "excluded_ambiguous_frames": excluded,
              "train_csv_classes": dict(Counter(map(int, yc))),
              "train_json_classes": dict(Counter(map(int, yj))), "models": {}}
    for source, y in (("csv_train", yc), ("train", yj)):
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, max_iter=2000, class_weight="balanced", random_state=42))
        model.fit(x, y)
        assert list(model[-1].classes_) == list(range(len(LABELS)))
        print(source, "optimizer_iterations", model[-1].n_iter_.tolist(), flush=True)
        outputs = {}
        for split in ("val", "test"):
            truth = load(split)
            pred = predict_split(model, truth)
            aps, tolerances = author_score.compute_mAPs(truth, pred, tolerances=[0, 1, 2, 4])
            outputs[split] = {"mAP_by_tolerance": [float(v) for v in aps],
                              "mAP_mean": float(np.mean(aps)),
                              "events_after_nms": sum(len(row["events"]) for row in pred),
                              "predictions": pred}
            print(source, split, "mAP", outputs[split]["mAP_mean"],
                  "predictions", outputs[split]["events_after_nms"], flush=True)
            if split == "test":
                all_rows = {row["video"]: row for row in load("all")}
                all_truth = [all_rows[row["video"]] for row in truth]
                assert [row["num_frames"] for row in all_truth] == [row["num_frames"] for row in truth]
                all_aps, _ = author_score.compute_mAPs(all_truth, pred, tolerances=[0, 1, 2, 4])
                outputs["all_test"] = {"mAP_by_tolerance": [float(v) for v in all_aps],
                                       "mAP_mean": float(np.mean(all_aps)),
                                       "prediction_ref": "test.predictions"}
                print(source, "all_test", "mAP", outputs["all_test"]["mAP_mean"], flush=True)
        result["models"][source] = outputs
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("finished_seconds", round(time.monotonic() - start, 1), "saved", OUT, flush=True)


if __name__ == "__main__":
    main()
