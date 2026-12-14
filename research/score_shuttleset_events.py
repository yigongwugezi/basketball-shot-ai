"""Score source-disjoint ShuttleSet hit time and A/B hitter predictions."""

import argparse
import bisect
import json
import math
from pathlib import Path

from fetch_shuttleset_labels import COMMIT
from qualify_shuttleset_event_rallies import SPLIT, qualify_match


TOLERANCES = (1, 3, 5)


def validate_predictions(data, split, videos):
    if data.get("dataset_commit") != COMMIT or data.get("split") != split:
        raise ValueError("Prediction commit or split does not match the frozen benchmark")
    predictions = data.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError("predictions must be a list")
    seen = set()
    for item in predictions:
        video, frame, player, score = (item.get(key) for key in
                                       ("video", "frame", "player", "score"))
        if video not in videos or type(frame) is not int or frame < 0:
            raise ValueError(f"Unknown video or invalid frame: {item}")
        if player not in ("A", "B", "NULL"):
            raise ValueError(f"Invalid player: {item}")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError(f"Invalid score: {item}")
        key = (video, frame)
        if key in seen:
            raise ValueError(f"More than one prediction at {key}")
        seen.add(key)
    return predictions


def match_events(predictions, events, tolerance, require_player):
    """Greedy confidence-first one-to-one matching within one rally."""
    ordered = sorted(predictions, key=lambda item: (-item["score"], item["frame"], item["player"]))
    available = set(range(len(events)))
    pairs = []
    for prediction in ordered:
        choices = (index for index in available
                   if abs(prediction["frame"] - events[index]["frame"]) <= tolerance
                   and (not require_player or prediction["player"] == events[index]["player"]))
        index = min(choices, key=lambda value: (abs(prediction["frame"] - events[value]["frame"]),
                                                events[value]["frame"]), default=None)
        if index is not None:
            available.remove(index)
            pairs.append((prediction, events[index]))
    tp = len(pairs)
    return {"tp": tp, "fp": len(predictions) - tp, "fn": len(events) - tp,
            "identity_wrong_among_time_matches": sum(
                prediction["player"] != event["player"] for prediction, event in pairs)}


def score_match(rallies, predictions, tolerance):
    starts = [rally["start"] for rally in rallies]
    grouped = [[] for _ in rallies]
    outside = 0
    for prediction in predictions:
        index = bisect.bisect_right(starts, prediction["frame"]) - 1
        if index < 0 or prediction["frame"] > rallies[index]["end"]:
            outside += 1
        else:
            grouped[index].append(prediction)
    result = {"events": sum(len(rally["events"]) for rally in rallies),
              "scored_frames": sum(rally["end"] - rally["start"] + 1 for rally in rallies),
              "predictions": sum(map(len, grouped)),
              "outside_domain_predictions": outside,
              "detection": {"tp": 0, "fp": 0, "fn": 0},
              "joint": {"tp": 0, "fp": 0, "fn": 0},
              "identity_wrong_among_time_matches": 0,
              "exact_frame_background_null": 0,
              "exact_frame_event_null": 0}
    for rally, proposals in zip(rallies, grouped):
        events = rally["events"]
        event_frames = {event["frame"] for event in events}
        predicted_frames = {prediction["frame"] for prediction in proposals}
        result["exact_frame_event_null"] += len(event_frames - predicted_frames)
        result["exact_frame_background_null"] += (
            rally["end"] - rally["start"] + 1 - len(event_frames)
            - len(predicted_frames - event_frames))
        detection = match_events(proposals, events, tolerance, False)
        joint = match_events(proposals, events, tolerance, True)
        for mode, scores in (("detection", detection), ("joint", joint)):
            for key in ("tp", "fp", "fn"):
                result[mode][key] += scores[key]
        result["identity_wrong_among_time_matches"] += detection[
            "identity_wrong_among_time_matches"]
    for mode in ("detection", "joint"):
        counts = result[mode]
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        counts["precision"] = tp / (tp + fp) if tp + fp else 0.0
        counts["recall"] = tp / (tp + fn) if tp + fn else 0.0
        counts["f1"] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return result


def evaluate(data, split, threshold):
    frozen = json.loads(SPLIT.read_text(encoding="utf-8"))
    if split not in frozen["splits"]:
        raise ValueError(f"Unknown split: {split}")
    videos = [item["video"] for item in frozen["splits"][split]["matches"]]
    predictions = validate_predictions(data, split, set(videos))
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    accepted = {video: [] for video in videos}
    explicit_null = below_threshold = 0
    for prediction in predictions:
        if prediction["player"] == "NULL":
            explicit_null += 1
        elif prediction["score"] < threshold:
            below_threshold += 1
        else:
            accepted[prediction["video"]].append(prediction)
    eligible = {video: qualify_match(video, include_clean=True)[1] for video in videos}
    output = {"dataset_commit": COMMIT, "split": split, "model": data.get("model"),
              "threshold": threshold, "submitted_rows": len(predictions),
              "explicit_null_rows": explicit_null, "below_threshold_rows": below_threshold,
              "matches_with_no_accepted_predictions": [video for video in videos
                                                      if not accepted[video]],
              "tolerances": {}}
    for tolerance in TOLERANCES:
        by_match = {video: score_match(eligible[video], accepted[video], tolerance)
                    for video in videos}
        macro = {}
        for mode in ("detection", "joint"):
            macro[mode] = {metric: sum(by_match[video][mode][metric] for video in videos) / len(videos)
                           for metric in ("precision", "recall", "f1")}
        output["tolerances"][str(tolerance)] = {"by_match": by_match, "source_macro": macro}
    return output


def self_test():
    events = [{"frame": 10, "player": "A"}, {"frame": 20, "player": "B"}]
    predictions = [{"frame": 11, "player": "A", "score": .9},
                   {"frame": 20, "player": "A", "score": .8}]
    assert match_events(predictions, events, 1, False)["tp"] == 2
    joint = match_events(predictions, events, 1, True)
    assert (joint["tp"], joint["fp"], joint["fn"]) == (1, 1, 1)
    rally = [{"rally": "sample", "start": 10, "end": 20, "events": events}]
    result = score_match(rally, predictions + [{"frame": 25, "player": "B", "score": .7}], 1)
    assert result["outside_domain_predictions"] == 1
    assert result["exact_frame_background_null"] == 8
    assert result["identity_wrong_among_time_matches"] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-test", action="store_true",
                        help="Explicitly open the frozen test split after method selection")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        parser.error("test split requires --allow-test after method and threshold freeze")
    self_test()
    data = json.loads(args.predictions.read_text(encoding="utf-8-sig"))
    result = evaluate(data, args.split, args.threshold)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"split": args.split, "threshold": args.threshold,
                      "matches": len(result["tolerances"]["3"]["by_match"]),
                      "source_macro_joint": result["tolerances"]["3"]["source_macro"]["joint"]},
                     indent=2))


if __name__ == "__main__":
    main()
