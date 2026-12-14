"""Audit the public PL-NBA annotation ZIP without extracting it."""

import argparse
import collections
import hashlib
import json
import re
import zipfile
from pathlib import PurePosixPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_path")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    raw = open(args.zip_path, "rb").read()
    summary = {
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "archive_bytes": len(raw),
    }
    games = collections.Counter()
    game_events = collections.Counter()
    game_shots = collections.Counter()
    labels = collections.Counter()
    outcomes = collections.Counter()
    players = set()
    missing = collections.Counter()
    issues = collections.Counter()
    second_parts = []
    frame_parts = []
    examples = []
    shot_labels = {"2ptShot", "3ptShot", "Layup", "Dunk", "FreeThrow"}
    shots = 0
    distinct_possessions = set()
    with zipfile.ZipFile(args.zip_path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"unsafe ZIP member: {member.filename}")
            if member.is_dir():
                continue
            if path.suffix != ".json":
                issues["non_json_file"] += 1
                continue
            obj = json.loads(archive.read(member))
            game = obj.get("video_id")
            games[game] += 1
            key = (game, obj.get("possession_id"))
            if key in distinct_possessions:
                issues["duplicate_possession_id"] += 1
            distinct_possessions.add(key)
            if len(path.parts) != 3 or not path.parts[1].startswith(str(game)):
                issues["game_path_mismatch"] += 1
            events = obj.get("events")
            if not isinstance(events, list):
                issues["missing_events_list"] += 1
                continue
            prev_start = None
            for event in events:
                game_events[game] += 1
                label = event.get("event_label")
                labels[str(label)] += 1
                outcomes[str(event.get("result"))] += 1
                if label == "nan" or event.get("result") == "nan":
                    issues["literal_nan_label_or_result"] += 1
                if not isinstance(label, str) or not isinstance(event.get("result"), str):
                    issues["non_string_event_label_or_result"] += 1
                    if len(examples) < 12:
                        examples.append({"file": member.filename, "event_id": event.get("event_id"), "issue": "non_string_label_or_result"})
                if label in shot_labels:
                    shots += 1
                    game_shots[game] += 1
                player = event.get("player")
                if not player:
                    missing["player"] += 1
                else:
                    players.add(str(player))
                timestamp = event.get("timestamp_video") or {}
                for side in ("start", "end"):
                    value = timestamp.get(side)
                    if not isinstance(value, str) or not re.fullmatch(r"\d{2}:\d{2}", value):
                        issues["bad_timestamp_format"] += 1
                        continue
                    seconds, frames = map(int, value.split(":"))
                    second_parts.append(seconds)
                    frame_parts.append(frames)
                    if side == "start":
                        start = (seconds, frames)
                        if prev_start is not None and start < prev_start:
                            issues["event_start_out_of_order"] += 1
                            if len(examples) < 12:
                                examples.append({"file": member.filename, "event_id": event.get("event_id"), "issue": "event_start_out_of_order"})
                        prev_start = start
                    elif "start" in timestamp and re.fullmatch(r"\d{2}:\d{2}", str(timestamp["start"])):
                        if (seconds, frames) < tuple(map(int, timestamp["start"].split(":"))):
                            issues["event_end_before_start"] += 1
                            if len(examples) < 12:
                                examples.append({"file": member.filename, "event_id": event.get("event_id"), "issue": "event_end_before_start"})
    summary.update({
        "games": len(games),
        "possessions": sum(games.values()),
        "events": sum(labels.values()),
        "shot_events": shots,
        "named_players": len(players),
        "games_possessions": dict(sorted(games.items())),
        "games_events": dict(sorted(game_events.items())),
        "games_shot_events": dict(sorted(game_shots.items())),
        "event_labels": dict(sorted(labels.items())),
        "event_outcomes": dict(sorted(outcomes.items())),
        "missing": dict(sorted(missing.items())),
        "issues": dict(sorted(issues.items())),
        "timestamp_max_second_part": max(second_parts, default=None),
        "timestamp_max_frame_part": max(frame_parts, default=None),
        "timestamp_frame_parts_at_least_30": sum(x >= 30 for x in frame_parts),
        "timestamp_frame_parts_equal_60": sum(x == 60 for x in frame_parts),
        "issue_examples": examples,
    })
    ordered_games = sorted(games, key=lambda game: hashlib.sha256(f"pl-nba-game-v1:{game}".encode()).hexdigest())
    summary["game_disjoint_split_v1"] = {
        "train": ordered_games[:22],
        "val": ordered_games[22:27],
        "test": ordered_games[27:],
    }
    with open(args.output, "w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(json.dumps({k: summary[k] for k in ("games", "possessions", "events", "shot_events", "named_players", "missing", "issues", "timestamp_max_frame_part", "timestamp_frame_parts_at_least_30")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
