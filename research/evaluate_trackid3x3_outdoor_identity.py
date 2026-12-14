"""Oracle-box, first-frame-initialized identity continuity on 12 Outdoor games."""

import csv
import gzip
import hashlib
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).parent
MANIFEST = HERE / "TRACKID3X3_OUTDOOR_INPUT_MANIFEST_2026-09-21.json"
MANIFEST_SHA = "40d264420506292f4af0c173b064b49ebcf10d8bbc64edf23773cace7df7998c"
OUTPUT = HERE / "TRACKID3X3_OUTDOOR_IDENTITY_SCORE_2026-09-21.json"
PREDICTIONS = HERE / "TRACKID3X3_OUTDOOR_IDENTITY_PREDICTIONS_2026-09-21.csv.gz"
METHODS = ("last_center", "constant_velocity")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_frames(path):
    frames = defaultdict(list)
    excluded_invalid = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) != 9:
                raise ValueError(f"invalid MOT row in {path}")
            frame, player_id = int(row[0]), int(row[1])
            if player_id <= 0:
                continue
            x, y, width, height = map(float, row[2:6])
            if not all(map(math.isfinite, (x, y, width, height))) or width <= 0 or height <= 0:
                excluded_invalid += 1
                continue
            frames[frame].append((player_id, (x, y, width, height)))
    excluded_duplicates = 0
    for frame in frames:
        counts = Counter(entry[0] for entry in frames[frame])
        ambiguous_ids = {player_id for player_id, count in counts.items() if count > 1}
        if ambiguous_ids:
            before = len(frames[frame])
            frames[frame] = [entry for entry in frames[frame] if entry[0] not in ambiguous_ids]
            excluded_duplicates += before - len(frames[frame])
        frames[frame].sort(key=lambda entry: entry[1])
        if not frames[frame]:
            raise ValueError(f"no qualified player boxes in {path}, frame {frame}")
    return frames, excluded_duplicates, excluded_invalid


def center(box):
    x, y, width, height = box
    return (x + width / 2, y + height / 2)


def target(track, frame, method):
    last = track["last_center"]
    if method == "constant_velocity" and track["previous_frame"] is not None:
        age = frame - track["last_frame"]
        prior_gap = track["last_frame"] - track["previous_frame"]
        if age <= 5 and prior_gap <= 5:
            horizon = min(age, 3)
            previous = track["previous_center"]
            return (last[0] + (last[0] - previous[0]) * horizon / prior_gap,
                    last[1] + (last[1] - previous[1]) * horizon / prior_gap)
    return last


def update(track, point, frame):
    track["previous_center"] = track["last_center"]
    track["previous_frame"] = track["last_frame"]
    track["last_center"] = point
    track["last_frame"] = frame


def run_game(frames, method):
    """Only first-frame labels are exposed; later inputs are sorted boxes."""
    first = min(frames)
    tracks = []
    assignments = {}
    next_anonymous = -1
    for frame in sorted(frames):
        entries = frames[frame]
        boxes = [box for _, box in entries]
        points = [center(box) for box in boxes]
        if frame == first:
            for (player_id, _), point in zip(entries, points):
                tracks.append({"label": player_id, "last_center": point, "last_frame": frame,
                               "previous_center": None, "previous_frame": None})
            assignments[frame] = [entry[0] for entry in entries]
            continue
        labels = [None] * len(points)
        if tracks and points:
            costs = [[math.dist(target(track, frame, method), point) for point in points]
                     for track in tracks]
            track_indices, box_indices = linear_sum_assignment(costs)
            for track_index, box_index in zip(track_indices, box_indices):
                track = tracks[int(track_index)]
                labels[int(box_index)] = track["label"]
                update(track, points[int(box_index)], frame)
        for i, label in enumerate(labels):
            if label is None:
                labels[i] = next_anonymous
                tracks.append({"label": next_anonymous, "last_center": points[i], "last_frame": frame,
                               "previous_center": None, "previous_frame": None})
                next_anonymous -= 1
        assignments[frame] = labels
    return assignments


def main():
    if sha256(MANIFEST) != MANIFEST_SHA:
        raise ValueError("source manifest changed")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["source_commit"] != "9822a3dde59fc80fbb5eaacd443e79e8b059d94e" or manifest["game_count"] != 12:
        raise ValueError("source scope changed")
    for game in manifest["games"]:
        for prefix in ("mot", "events"):
            path = Path(game[f"{prefix}_path"])
            if path.stat().st_size != game[f"{prefix}_bytes"] or sha256(path) != game[f"{prefix}_sha256"]:
                raise ValueError(f"source changed: {path}")
    output = {"protocol": {"input_manifest_sha256": MANIFEST_SHA,
                           "oracle_person_boxes": True, "first_frame_identity_oracle": True,
                           "no_later_identity_labels_in_predictor": True,
                           "no_training": True, "velocity_max_gap_frames": 5,
                           "velocity_horizon_cap_frames": 3,
                           "methods": METHODS}, "games": {}}
    with PREDICTIONS.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("game", "frame", "gt_player_id", *METHODS))
                for game in manifest["games"]:
                    frames, excluded_duplicates, excluded_invalid = read_frames(game["mot_path"])
                    if len(frames) != game["annotated_frames"]:
                        raise ValueError(f"annotation count changed: {game['game']}")
                    if excluded_duplicates != 2 * game["extra_duplicate_positive_id_rows"]:
                        raise ValueError(f"duplicate-ID denominator changed: {game['game']}")
                    if excluded_invalid != len(game["invalid_positive_id_boxes"]):
                        raise ValueError(f"invalid-box denominator changed: {game['game']}")
                    assignments = {method: run_game(frames, method) for method in METHODS}
                    scores = {method: {"correct_boxes": 0, "identity_switches": 0,
                                       "all_six_correct_frames": 0} for method in METHODS}
                    previous = {method: {} for method in METHODS}
                    total_boxes, six_player_frames = 0, 0
                    for frame in sorted(frames):
                        entries = frames[frame]
                        if len(entries) == 6:
                            six_player_frames += 1
                        total_boxes += len(entries)
                        for method in METHODS:
                            labels = assignments[method][frame]
                            if len(labels) != len(entries):
                                raise ValueError("prediction width changed")
                            scores[method]["correct_boxes"] += sum(label == entry[0] for label, entry in zip(labels, entries))
                            if len(entries) == 6 and all(label == entry[0] for label, entry in zip(labels, entries)):
                                scores[method]["all_six_correct_frames"] += 1
                            for label, (gt_id, _) in zip(labels, entries):
                                last = previous[method].get(gt_id)
                                if last is not None and last[0] == frame - 1 and last[1] != label:
                                    scores[method]["identity_switches"] += 1
                                previous[method][gt_id] = (frame, label)
                        for i, (gt_id, _) in enumerate(entries):
                            writer.writerow((game["game"], frame, gt_id,
                                             *(assignments[method][frame][i] for method in METHODS)))
                    output["games"][game["game"]] = {
                        "total_positive_id_boxes": total_boxes,
                        "annotated_frames": len(frames), "six_player_frames": six_player_frames,
                        "excluded_duplicate_id_rows": excluded_duplicates,
                        "excluded_invalid_box_rows": excluded_invalid,
                        "first_frame_visible_ids": game["first_frame_player_ids"],
                        "methods": {method: {**scores[method],
                                             "identity_accuracy": scores[method]["correct_boxes"] / total_boxes,
                                             "all_six_correct_fraction": scores[method]["all_six_correct_frames"] / six_player_frames
                                             if six_player_frames else None} for method in METHODS},
                    }
                    print(game["game"], {method: scores[method]["correct_boxes"] for method in METHODS}, flush=True)
    totals = {}
    for method in METHODS:
        correct = sum(game["methods"][method]["correct_boxes"] for game in output["games"].values())
        boxes = sum(game["total_positive_id_boxes"] for game in output["games"].values())
        six_correct = sum(game["methods"][method]["all_six_correct_frames"] for game in output["games"].values())
        six_frames = sum(game["six_player_frames"] for game in output["games"].values())
        totals[method] = {"correct_boxes": correct, "total_positive_id_boxes": boxes,
                          "pooled_identity_accuracy": correct / boxes,
                          "game_macro_identity_accuracy": statistics.mean(
                              game["methods"][method]["identity_accuracy"] for game in output["games"].values()),
                          "identity_switches": sum(game["methods"][method]["identity_switches"]
                                                   for game in output["games"].values()),
                          "all_six_correct_frames": six_correct, "six_player_frames": six_frames,
                          "pooled_all_six_correct_fraction": six_correct / six_frames}
    output["overall"] = totals
    output["prediction_file_sha256"] = sha256(PREDICTIONS)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
