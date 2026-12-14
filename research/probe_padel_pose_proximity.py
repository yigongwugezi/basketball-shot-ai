"""Held-out broad-shot baseline from oracle ball and pose wrist proximity."""

import json
import math
import sys
import zipfile
from collections import defaultdict

from audit_padeltracker100 import ZIP, frame_number
from probe_padel_shot_window_baselines import (SOURCES, fit_threshold, metrics,
                                               ranking_metrics, rows_for_source)


FEATURES = ("neg_wrist_distance_px", "neg_wrist_distance_height")


def pose_wrists(archive, source):
    pose = json.loads(archive.read(f"{source}_pose.json"))
    image_frame = {image["id"]: frame_number(image["file_name"]) for image in pose["images"]}
    wrists = defaultdict(list)
    for annotation in pose["annotations"]:
        frame = image_frame[annotation["image_id"]]
        height = annotation["bbox"][3]
        if height <= 0:
            continue
        points = annotation["keypoints"]
        for wrist_index in (9, 10):
            x, y, visibility = points[3 * wrist_index:3 * wrist_index + 3]
            if visibility > 0:
                wrists[frame].append((x, y, height))
    return wrists


def ball_centers(archive, source):
    data = json.loads(archive.read(f"{source}_ball.json"))
    image_frame = {image["id"]: frame_number(image["file_name"]) for image in data["images"]}
    boxes = defaultdict(list)
    for annotation in data["annotations"]:
        x, y, w, h = annotation["bbox"]
        boxes[image_frame[annotation["image_id"]]].append((x + w / 2, y + h / 2))
    return {frame: values[0] for frame, values in boxes.items() if len(values) == 1}


def experiment(offset=0):
    sources = {}
    with zipfile.ZipFile(ZIP) as archive:
        for source in SOURCES:
            data = rows_for_source(archive, source)
            rows = data["rows"]
            wrists = pose_wrists(archive, source)
            missing = sum(not wrists.get(row["frame"] + offset) for row in rows)
            balls = ball_centers(archive, source)
            for row in rows:
                x, y = balls[row["frame"]]
                distances = [(math.hypot(x - wx, y - wy), height)
                             for wx, wy, height in wrists.get(row["frame"] + offset, ())]
                row[FEATURES[0]] = -min((distance for distance, _ in distances), default=math.inf)
                row[FEATURES[1]] = -min((distance / height for distance, height in distances),
                                        default=math.inf)
            sources[source] = {"rows": rows, "missing_wrist_rows": missing,
                               "eligible_rows": len(rows),
                               "eligible_positive": sum(row["label"] for row in rows)}
    results = {"pose_frame_offset": offset,
               "source_counts": {source: {key: value for key, value in data.items()
                                  if key != "rows"} for source, data in sources.items()},
               "folds": {}}
    for train, test in ((SOURCES[0], SOURCES[1]), (SOURCES[1], SOURCES[0])):
        trained, heldout = sources[train]["rows"], sources[test]["rows"]
        fold = {"train_source": train, "test_source": test,
                "always_positive": metrics(heldout), "features": {}}
        for feature in FEATURES:
            threshold = fit_threshold(trained, feature)
            fold["features"][feature] = {
                "threshold": round(threshold, 6),
                "train": metrics(trained, feature, threshold),
                "test": metrics(heldout, feature, threshold),
                "test_ranking": ranking_metrics(heldout, feature),
            }
        fold_name = "F_to_M" if train == SOURCES[0] else "M_to_F"
        results["folds"][fold_name] = fold
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(int(sys.argv[1]) if len(sys.argv) > 1 else 0), indent=2))
