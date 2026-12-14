"""Score frame-specific stroke and hitter-side predictions on held-out videos."""

import argparse
import json
from pathlib import Path


PREFIXES = ("left_forehand_", "left_backhand_", "right_forehand_", "right_backhand_")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def f1(tp, predictions, targets):
    return ratio(2 * tp, predictions + targets)


def score_video(truth, predictions, tolerance):
    truth = sorted(truth)
    predictions = sorted(predictions, key=lambda row: row["frame"])
    if any(right[0] - left[0] <= 2 * tolerance for left, right in zip(truth, truth[1:])):
        raise ValueError("truth windows overlap; this simple one-to-one matcher is not applicable")
    used = set()
    matches = []
    for frame, side in truth:
        candidates = [index for index, row in enumerate(predictions)
                      if index not in used and abs(row["frame"] - frame) <= tolerance]
        if not candidates:
            continue
        index = min(candidates, key=lambda candidate: (abs(predictions[candidate]["frame"] - frame), candidate))
        used.add(index)
        matches.append((frame, side, predictions[index]))
    event_tp = len(matches)
    joint_tp = sum(side == prediction["side"] for _, side, prediction in matches)
    identity_unknown = sum(prediction["side"] is None for _, _, prediction in matches)
    result = {"truth": len(truth), "predictions": len(predictions),
              "event_tp": event_tp, "event_fp": len(predictions) - event_tp,
              "event_fn": len(truth) - event_tp, "event_f1": f1(event_tp, len(predictions), len(truth)),
              "joint_tp": joint_tp, "joint_fp": len(predictions) - joint_tp,
              "joint_fn": len(truth) - joint_tp, "joint_f1": f1(joint_tp, len(predictions), len(truth)),
              "hitter_accuracy_on_matched": ratio(joint_tp, event_tp),
              "hitter_unknown_on_matched": identity_unknown}
    return result


def load_truth(repo, metadata):
    truth = {}
    root = Path(repo) / "data" / "raw" / "game_data" / "test"
    for name, video in sorted(metadata.items()):
        if not name.startswith("test_"):
            continue
        events = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        rows = sorted((int(frame), label.split("_", 1)[0]) for frame, label in events.items()
                      if label.startswith(PREFIXES))
        if any(frame < 0 or frame >= video["frames"] for frame, _ in rows):
            raise ValueError(f"stroke annotation outside published video: {name}")
        truth[name] = rows
    if len(truth) != 7:
        raise ValueError("expected all seven published test video sources")
    return truth


def controls(truth, kind):
    if kind == "empty":
        return {name: [] for name in truth}
    if kind in ("oracle", "oracle_right", "oracle_shift_6"):
        return {name: [{"frame": frame + (6 if kind == "oracle_shift_6" else 0),
                        "side": ("right" if kind == "oracle_right" else side)}
                       for frame, side in rows] for name, rows in truth.items()}
    raise ValueError(kind)


def validate_predictions(predictions, metadata, truth):
    if set(predictions) != set(truth):
        raise ValueError("prediction keys must exactly match all seven test video IDs")
    for name, rows in predictions.items():
        if not isinstance(rows, list):
            raise ValueError(f"predictions must be a list: {name}")
        for row in rows:
            if (not isinstance(row, dict) or isinstance(row.get("frame"), bool)
                    or not isinstance(row.get("frame"), int)
                    or not 0 <= row["frame"] < metadata[name]["frames"]
                    or row.get("side") not in ("left", "right", None)):
                raise ValueError(f"invalid prediction: {name} {row}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--video-metadata", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions")
    source.add_argument("--control", choices=("empty", "oracle", "oracle_right", "oracle_shift_6"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metadata = json.loads(Path(args.video_metadata).read_text(encoding="utf-8"))
    truth = load_truth(args.repo, metadata)
    predictions = (json.loads(Path(args.predictions).read_text(encoding="utf-8")) if args.predictions
                   else controls(truth, args.control))
    validate_predictions(predictions, metadata, truth)
    scores = {}
    for tolerance in (1, 3, 5):
        per_source = {name: score_video(rows, predictions[name], tolerance) for name, rows in truth.items()}
        aggregate = {key: sum(row[key] for row in per_source.values())
                     for key in ("truth", "predictions", "event_tp", "event_fp", "event_fn",
                                 "joint_tp", "joint_fp", "joint_fn", "hitter_unknown_on_matched")}
        aggregate["event_f1"] = f1(aggregate["event_tp"], aggregate["predictions"], aggregate["truth"])
        aggregate["joint_f1"] = f1(aggregate["joint_tp"], aggregate["predictions"], aggregate["truth"])
        aggregate["source_macro_event_f1"] = sum(row["event_f1"] for row in per_source.values()) / len(per_source)
        aggregate["source_macro_joint_f1"] = sum(row["joint_f1"] for row in per_source.values()) / len(per_source)
        active = {name: row for name, row in per_source.items() if row["predictions"]}
        active_counts = {key: sum(row[key] for row in active.values())
                         for key in ("truth", "predictions", "event_tp", "event_fp", "event_fn",
                                     "joint_tp", "joint_fp", "joint_fn")}
        active_counts["event_f1"] = f1(active_counts["event_tp"], active_counts["predictions"], active_counts["truth"])
        active_counts["joint_f1"] = f1(active_counts["joint_tp"], active_counts["predictions"], active_counts["truth"])
        active_counts["source_macro_joint_f1"] = (sum(row["joint_f1"] for row in active.values()) / len(active)
                                                   if active else 0.0)
        scores[str(tolerance)] = {"aggregate": aggregate, "active_sources": list(active),
                                  "active_subset": active_counts, "per_source": per_source}
    result = {"prediction_source": args.predictions or f"CONTROL:{args.control}",
              "tolerances_frames": [1, 3, 5], "scores": scores}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({tol: value["aggregate"] for tol, value in scores.items()}))


if __name__ == "__main__":
    main()
