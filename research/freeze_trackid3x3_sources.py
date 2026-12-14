"""Hash and audit released TrackID3x3 Outdoor player/event labels."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/source_repos/trackid3x3")
OUTPUT = Path(__file__).with_name("TRACKID3X3_OUTDOOR_INPUT_MANIFEST_2026-09-21.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    mot_dir = ROOT / "ground_truth/Outdoor/MOT"
    event_dir = ROOT / "ground_truth/Outdoor/delimitation_frames"
    mot_files = sorted(mot_dir.glob("IMG_*.txt"))
    if len(mot_files) != 12:
        raise ValueError("expected 12 Outdoor games")
    games = []
    for path in mot_files:
        events_path = event_dir / f"{path.stem}.csv"
        if not events_path.is_file():
            raise ValueError(f"missing event file: {events_path}")
        frame_ids = defaultdict(list)
        invalid_box_rows = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                parts = line.strip().split(",")
                if len(parts) != 9:
                    raise ValueError(f"bad MOT row: {path}")
                frame, player_id = int(parts[0]), int(parts[1])
                frame_ids[frame].append(player_id)
                x, y, width, height = map(float, parts[2:6])
                if player_id > 0 and (not all(map(math.isfinite, (x, y, width, height)))
                                      or width <= 0 or height <= 0):
                    invalid_box_rows.append({"frame": frame, "player_id": player_id,
                                             "xywh": [x, y, width, height]})
        events = []
        with events_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                match = re.fullmatch(r"\s*(\d+)\s*\((.+)\)\s*", row[0])
                if match is None:
                    raise ValueError(f"bad event label: {path.stem}: {row}")
                events.append({"frame": int(match.group(1)), "type": match.group(2)})
        if not frame_ids or min(frame_ids) != 1:
            raise ValueError(f"invalid frame start: {path}")
        games.append({"game": path.stem, "mot_path": str(path), "mot_bytes": path.stat().st_size,
                      "mot_sha256": digest(path), "events_path": str(events_path),
                      "events_bytes": events_path.stat().st_size, "events_sha256": digest(events_path),
                      "mot_rows": sum(map(len, frame_ids.values())), "annotated_frames": len(frame_ids),
                      "last_annotated_frame": max(frame_ids), "first_frame_player_ids":
                      sorted(i for i in frame_ids[1] if i > 0),
                      "id_zero_rows": sum(ids.count(0) for ids in frame_ids.values()),
                      "non_six_player_frames": sum(sum(i > 0 for i in ids) != 6 for ids in frame_ids.values()),
                      "duplicate_positive_id_frames": sum(
                          len({i for i in ids if i > 0}) < sum(i > 0 for i in ids)
                          for ids in frame_ids.values()),
                      "extra_duplicate_positive_id_rows": sum(
                          sum(i > 0 for i in ids) - len({i for i in ids if i > 0})
                          for ids in frame_ids.values()),
                      "invalid_positive_id_boxes": invalid_box_rows,
                      "events": events})
    result = {"source_repo": "https://github.com/open-starlab/TrackID3x3",
              "source_commit": "9822a3dde59fc80fbb5eaacd443e79e8b059d94e",
              "scope": "released Outdoor annotations only; no video downloaded",
              "game_count": len(games), "mot_rows": sum(game["mot_rows"] for game in games),
              "annotated_frames": sum(game["annotated_frames"] for game in games),
              "event_type_counts": dict(Counter(e["type"] for game in games for e in game["events"])),
              "games": games}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("game_count", "mot_rows", "annotated_frames",
                                                "event_type_counts")}, indent=2))


if __name__ == "__main__":
    main()
