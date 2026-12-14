"""Two-source held-out oracle-ball motion baselines for broad shot windows."""

import csv
import io
import json
import math
import zipfile
from collections import defaultdict

from audit_padeltracker100 import ZIP, frame_number


FEATURES = ("speed", "causal_turn", "offline_turn")
SOURCES = ("2022_BCN_FinalF_1", "2022_BCN_FinalM_1")


def rows_for_source(archive, source):
    data = json.loads(archive.read(f"{source}_ball.json"))
    image_frame = {image["id"]: frame_number(image["file_name"]) for image in data["images"]}
    boxes = defaultdict(list)
    for annotation in data["annotations"]:
        x, y, w, h = annotation["bbox"]
        boxes[image_frame[annotation["image_id"]]].append((x + w / 2, y + h / 2))
    points = {frame: candidates[0] for frame, candidates in boxes.items() if len(candidates) == 1}
    shot_rows = list(csv.DictReader(
        io.StringIO(archive.read(f"{source}_shots.csv").decode("utf-8-sig")), delimiter=";"
    ))
    labels = {frame_number(row["file_name"]): int(row["has_shot"]) for row in shot_rows}
    rows = []
    for t, label in sorted(labels.items()):
        if not all(t + offset in points for offset in (-2, -1, 0, 1)):
            continue
        a, b, c, d = (points[t + offset] for offset in (-2, -1, 0, 1))
        speed = math.dist(b, c)
        causal = math.hypot(c[0] - 2 * b[0] + a[0], c[1] - 2 * b[1] + a[1])
        offline = math.hypot(d[0] - 2 * c[0] + b[0], d[1] - 2 * c[1] + b[1])
        rows.append({"frame": t, "label": label, "speed": speed,
                     "causal_turn": causal, "offline_turn": offline})
    return {
        "shot_csv_rows": len(shot_rows),
        "shot_csv_positive": sum(labels.values()),
        "eligible_rows": len(rows),
        "eligible_positive": sum(row["label"] for row in rows),
        "rows": rows,
    }


def fit_threshold(rows, feature):
    ordered = sorted(((row[feature], row["label"]) for row in rows), reverse=True)
    positive = sum(label for _, label in ordered)
    tp = fp = 0
    best_f1 = -1.0
    best_threshold = None
    index = 0
    while index < len(ordered):
        threshold = ordered[index][0]
        while index < len(ordered) and ordered[index][0] == threshold:
            tp += ordered[index][1]
            fp += 1 - ordered[index][1]
            index += 1
        fn = positive - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best_f1, best_threshold = f1, threshold
    return best_threshold


def metrics(rows, feature=None, threshold=None):
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = feature is None or row[feature] >= threshold
        positive = row["label"] == 1
        if predicted and positive:
            tp += 1
        elif predicted:
            fp += 1
        elif positive:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "predicted_positive": tp + fp}


def ranking_metrics(rows, feature):
    ordered = sorted(((row[feature], row["label"]) for row in rows), reverse=True)
    positive = sum(label for _, label in ordered)
    negative = len(ordered) - positive
    seen_positive = 0
    seen_count = 0
    ap_sum = 0.0
    index = 0
    while index < len(ordered):
        score = ordered[index][0]
        group_positive = group_count = 0
        while index < len(ordered) and ordered[index][0] == score:
            group_positive += ordered[index][1]
            group_count += 1
            index += 1
        seen_positive += group_positive
        seen_count += group_count
        ap_sum += group_positive * (seen_positive / seen_count)
    # AUC is the probability a random positive outranks a negative, with ties=0.5.
    wins = 0.0
    lower_negatives = 0
    index = len(ordered) - 1
    while index >= 0:
        score = ordered[index][0]
        group_positive = group_negative = 0
        while index >= 0 and ordered[index][0] == score:
            group_positive += ordered[index][1]
            group_negative += 1 - ordered[index][1]
            index -= 1
        wins += group_positive * (lower_negatives + group_negative / 2)
        lower_negatives += group_negative
    return {"average_precision": round(ap_sum / positive, 4),
            "auroc": round(wins / (positive * negative), 4)}


def experiment():
    with zipfile.ZipFile(ZIP) as archive:
        sources = {source: rows_for_source(archive, source) for source in SOURCES}
    results = {"source_counts": {
        source: {key: value for key, value in data.items() if key != "rows"}
        for source, data in sources.items()
    }, "folds": {}}
    for train, test in ((SOURCES[0], SOURCES[1]), (SOURCES[1], SOURCES[0])):
        trained, heldout = sources[train]["rows"], sources[test]["rows"]
        fold = {"train_source": train, "test_source": test,
                "always_positive": metrics(heldout), "features": {}}
        for feature in FEATURES:
            threshold = fit_threshold(trained, feature)
            fold["features"][feature] = {
                "threshold_px": round(threshold, 6),
                "train": metrics(trained, feature, threshold),
                "test": metrics(heldout, feature, threshold),
                "test_ranking": ranking_metrics(heldout, feature),
            }
        train_id = "F" if train == SOURCES[0] else "M"
        test_id = "F" if test == SOURCES[0] else "M"
        results["folds"][f"{train_id}_to_{test_id}"] = fold
    return results


if __name__ == "__main__":
    check = [{"label": label, "speed": score} for score, label in ((3, 1), (2, 0), (1, 0))]
    assert fit_threshold(check, "speed") == 3
    assert metrics(check, "speed", 3)["f1"] == 1.0
    assert ranking_metrics(check, "speed") == {"average_precision": 1.0, "auroc": 1.0}
    print(json.dumps(experiment(), ensure_ascii=False, indent=2))
