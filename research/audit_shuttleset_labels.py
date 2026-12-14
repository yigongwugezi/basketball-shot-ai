"""Audit pinned ShuttleSet stroke labels and freeze match-level source groups."""

import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from fetch_shuttleset_labels import DEST, MANIFEST


OUTPUT = Path(__file__).with_name("shuttleset_label_audit_2026-09-21.json")


def read_csv(path):
    # Only ASCII field names, frame numbers, IDs, and player codes are evaluated.
    text = path.read_bytes().decode("utf-8-sig", errors="replace")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def frame_number(value):
    try:
        number = float(value)
        return int(number) if number.is_integer() and number >= 0 else None
    except (TypeError, ValueError):
        return None


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    meta = read_csv(DEST / "ShuttleSet/set/match.csv")
    by_video = {row["video"]: row for row in meta}
    if len(by_video) != len(meta):
        raise ValueError("Duplicate match video keys")
    source_urls = defaultdict(list)
    for row in meta:
        source_urls[row["url"].strip()].append(row["video"])
    sets = defaultdict(list)
    for item in manifest["files"]:
        path = Path(item["path"])
        if path.suffix == ".csv" and path.name.startswith("set") and path.parent.name != "set":
            sets[path.parent.name].append(path)
    result = {
        "commit": manifest["commit"], "match_rows": len(meta),
        "unique_source_urls": len(source_urls),
        "duplicate_source_urls": {url: videos for url, videos in source_urls.items()
                                  if len(videos) > 1},
        "match_folders_without_metadata": sorted(set(sets) - set(by_video)),
        "metadata_without_match_folder": sorted(set(by_video) - set(sets)),
        "set_file_count": sum(map(len, sets.values())),
        "match_set_count_mismatches": {},
        "match_event_counts": {},
        "total_rows": 0, "valid_frame_rows": 0,
        "missing_or_invalid_frames": 0, "invalid_player_codes": Counter(),
        "duplicate_frames_within_match": 0,
        "duplicate_frames_by_match": {},
        "frames_with_conflicting_hitters": 0,
        "conflicting_hitter_frames_by_match": {},
        "duplicate_frame_examples": [],
        "nonascending_frame_steps": 0,
        "strictly_decreasing_frame_steps": 0,
        "strictly_decreasing_by_match": {},
        "nonascending_examples": [],
        "missing_rally_values": 0,
        "missing_ball_round_values": 0,
    }
    for video, paths in sorted(sets.items()):
        if video in by_video and len(paths) != int(by_video[video]["set"]):
            result["match_set_count_mismatches"][video] = {
                "expected": int(by_video[video]["set"]), "actual": len(paths)}
        seen_frames = {}
        event_count = 0
        duplicate_count = 0
        decreasing_count = 0
        hitters_by_frame = defaultdict(set)
        for path in sorted(paths):
            prior = -1
            for line_number, row in enumerate(read_csv(DEST / path), start=2):
                result["total_rows"] += 1
                event_count += 1
                frame = frame_number(row.get("frame_num"))
                if frame is None:
                    result["missing_or_invalid_frames"] += 1
                else:
                    result["valid_frame_rows"] += 1
                    if frame in seen_frames:
                        result["duplicate_frames_within_match"] += 1
                        duplicate_count += 1
                        if len(result["duplicate_frame_examples"]) < 12:
                            result["duplicate_frame_examples"].append({
                                "video": video, "frame": frame,
                                "first": seen_frames[frame],
                                "second": {"file": str(path), "line": line_number,
                                           "rally": row["rally"], "ball_round": row["ball_round"],
                                           "player": row["player"]}})
                    else:
                        seen_frames[frame] = {"file": str(path), "line": line_number,
                                              "rally": row["rally"],
                                              "ball_round": row["ball_round"],
                                              "player": row["player"]}
                    if frame <= prior:
                        result["nonascending_frame_steps"] += 1
                        result["strictly_decreasing_frame_steps"] += frame < prior
                        decreasing_count += frame < prior
                        if len(result["nonascending_examples"]) < 12:
                            result["nonascending_examples"].append({
                                "video": video, "file": str(path), "line": line_number,
                                "previous_frame": prior, "frame": frame,
                                "rally": row["rally"], "ball_round": row["ball_round"]})
                    prior = frame
                player = row.get("player", "").strip()
                if frame is not None:
                    hitters_by_frame[frame].add(player)
                if player not in ("A", "B"):
                    result["invalid_player_codes"][player] += 1
                result["missing_rally_values"] += not bool(row.get("rally", "").strip())
                result["missing_ball_round_values"] += not bool(row.get("ball_round", "").strip())
        result["match_event_counts"][video] = event_count
        if duplicate_count:
            result["duplicate_frames_by_match"][video] = duplicate_count
        if decreasing_count:
            result["strictly_decreasing_by_match"][video] = decreasing_count
        conflicting = sum(len(hitters) > 1 for hitters in hitters_by_frame.values())
        result["frames_with_conflicting_hitters"] += conflicting
        if conflicting:
            result["conflicting_hitter_frames_by_match"][video] = conflicting
    result["invalid_player_codes"] = dict(result["invalid_player_codes"])
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "match_event_counts"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
