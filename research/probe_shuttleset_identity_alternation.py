"""Oracle-first-hitter alternation baselines on frozen clean ShuttleSet rallies."""

import argparse
import json
from pathlib import Path

from qualify_shuttleset_event_rallies import SPLIT, qualify_match


OUTPUT = Path(__file__).with_name("shuttleset_identity_alternation_train_val_v1.json")


def other(player):
    return "B" if player == "A" else "A"


def score_match(video):
    _, rallies = qualify_match(video, include_clean=True)
    counts = {"rallies": len(rallies), "seed_events": len(rallies), "subsequent_events": 0,
              "copy_first_correct": 0, "parity_from_first_correct": 0,
              "flip_previous_GT_correct": 0}
    for rally in rallies:
        players = [event["player"] for event in rally["events"]]
        first = players[0]
        for index in range(1, len(players)):
            truth = players[index]
            counts["subsequent_events"] += 1
            counts["copy_first_correct"] += truth == first
            counts["parity_from_first_correct"] += truth == (first if index % 2 == 0 else other(first))
            counts["flip_previous_GT_correct"] += truth == other(players[index - 1])
    denominator = counts["subsequent_events"]
    for feature in ("copy_first", "parity_from_first", "flip_previous_GT"):
        counts[f"{feature}_accuracy"] = counts[f"{feature}_correct"] / denominator
    counts["same_hitter_transitions"] = denominator - counts["flip_previous_GT_correct"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), nargs="+",
                        default=("train", "val"))
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if "test" in args.split and not args.allow_test:
        parser.error("test requires --allow-test after methods are frozen")
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    result = {"dataset_commit": split["dataset_commit"], "splits": {}}
    for name in args.split:
        matches = {entry["video"]: score_match(entry["video"])
                   for entry in split["splits"][name]["matches"]}
        macro = {feature: sum(data[f"{feature}_accuracy"] for data in matches.values()) / len(matches)
                 for feature in ("copy_first", "parity_from_first", "flip_previous_GT")}
        result["splits"][name] = {"match_count": len(matches),
                                  "subsequent_events": sum(x["subsequent_events"] for x in matches.values()),
                                  "same_hitter_transitions": sum(x["same_hitter_transitions"] for x in matches.values()),
                                  "source_macro_accuracy": macro, "matches": matches}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in data.items() if key != "matches"}
                      for name, data in result["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
