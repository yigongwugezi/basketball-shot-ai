"""Count whether public amateur hit frames have explicit ball absence labels."""

import argparse
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    per_match = defaultdict(Counter)
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(args.dir / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            for hit_path in sorted(n for n in names if "/player_hit/" in n and n.endswith(".csv")):
                prefix, file_name = hit_path.split("/player_hit/")
                stem = file_name.removesuffix(".mp4_player_hit.csv")
                ball_path = f"{prefix}/ball_trajectory/{stem}_ball.csv"
                video_path = f"{prefix}/rally_video/{stem}.mp4"
                if ball_path not in names or video_path not in names:
                    continue
                ball = {int(row["Frame"]): row for row in read_csv(archive, ball_path)}
                for hit in read_csv(archive, hit_path):
                    if int(hit["player_hit"]) <= 0:
                        continue
                    row = ball.get(int(hit["frame"]))
                    state = "missing_ball_row" if row is None else (
                        "visible_ball" if int(row["Visibility"]) == 1 else "explicit_invisible_ball"
                    )
                    per_match[prefix][state] += 1
    result = {"per_match": {k: dict(v) for k, v in per_match.items()}}
    result["total"] = dict(sum(per_match.values(), Counter()))
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
