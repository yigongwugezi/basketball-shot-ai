"""Apply the frozen ShuttleSet event-evaluation rally eligibility rules."""

import json
from collections import defaultdict
from pathlib import Path

from audit_shuttleset_labels import frame_number, read_csv
from fetch_shuttleset_labels import DEST


SPLIT = Path(__file__).with_name("shuttleset_source_split_v1.json")
OUTPUT = Path(__file__).with_name("shuttleset_event_rally_eligibility_v1.json")


def strictly_increasing(values):
    return all(left < right for left, right in zip(values, values[1:]))


def qualify_match(video, include_clean=False):
    directory = DEST / "ShuttleSet/set" / video
    rallies = {}
    frame_owners = defaultdict(set)
    for path in sorted(directory.glob("set*.csv")):
        grouped = defaultdict(list)
        for row in read_csv(path):
            grouped[row["rally"]].append(row)
        for rally_id, rows in grouped.items():
            key = f"{path.name}:{rally_id}"
            frames = [frame_number(row["frame_num"]) for row in rows]
            rounds = []
            for row in rows:
                try:
                    rounds.append(float(row["ball_round"]))
                except ValueError:
                    rounds.append(None)
            reasons = []
            if len(rows) < 2:
                reasons.append("fewer_than_two_strokes")
            if any(frame is None for frame in frames):
                reasons.append("invalid_frame")
            elif not strictly_increasing(frames):
                reasons.append("nonincreasing_frame")
            if any(row["player"] not in ("A", "B") for row in rows):
                reasons.append("invalid_player")
            if any(value is None for value in rounds):
                reasons.append("invalid_ball_round")
            elif not strictly_increasing(rounds):
                reasons.append("nonincreasing_ball_round")
            for frame in frames:
                if frame is not None:
                    frame_owners[frame].add(key)
            rallies[key] = {"rows": len(rows), "frames": frames,
                            "players": [row["player"] for row in rows],
                            "reasons": reasons}
    for owners in frame_owners.values():
        if len(owners) > 1:
            for key in owners:
                if "cross_rally_frame_collision" not in rallies[key]["reasons"]:
                    rallies[key]["reasons"].append("cross_rally_frame_collision")
    candidates = sorted((min(item["frames"]), max(item["frames"]), key)
                        for key, item in rallies.items() if not item["reasons"])
    active = []
    for start, end, key in candidates:
        active = [(other_end, other_key) for other_end, other_key in active
                  if other_end >= start]
        if active:
            rallies[key]["reasons"].append("overlapping_rally_interval")
            for _, other_key in active:
                if "overlapping_rally_interval" not in rallies[other_key]["reasons"]:
                    rallies[other_key]["reasons"].append("overlapping_rally_interval")
        active.append((end, key))
    clean = [(key, item) for key, item in rallies.items() if not item["reasons"]]
    reason_counts = defaultdict(int)
    for item in rallies.values():
        for reason in item["reasons"]:
            reason_counts[reason] += 1
    summary = {"total_rallies": len(rallies), "total_strokes": sum(item["rows"] for item in rallies.values()),
            "eligible_rallies": len(clean),
            "eligible_strokes": sum(item["rows"] for _, item in clean),
            "eligible_scored_frames": sum(item["frames"][-1] - item["frames"][0] + 1
                                          for _, item in clean),
            "exclusion_reasons_rallies": dict(sorted(reason_counts.items()))}
    if not include_clean:
        return summary
    details = [{"rally": key, "start": item["frames"][0],
                "end": item["frames"][-1],
                "events": [{"frame": frame, "player": player}
                           for frame, player in zip(item["frames"], item["players"])]}
               for key, item in clean]
    return summary, sorted(details, key=lambda item: (item["start"], item["rally"]))


def main():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    matches = {}
    splits = {}
    for name, group in split["splits"].items():
        videos = [match["video"] for match in group["matches"]]
        for video in videos:
            matches[video] = qualify_match(video)
        splits[name] = {key: sum(matches[video][key] for video in videos)
                        for key in ("total_rallies", "total_strokes", "eligible_rallies",
                                    "eligible_strokes", "eligible_scored_frames")}
    result = {"dataset_commit": split["dataset_commit"], "splits": splits,
              "matches": matches}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    main()
