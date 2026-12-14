"""Match public video, manual shuttle and hit CSVs by exact archive path."""

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path


def rows(archive, name):
    text = archive.read(name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for domain in ("pro", "am_singles", "am_doubles"):
        with zipfile.ZipFile(args.dir / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            videos = sorted(n for n in names if "/rally_video/" in n and n.endswith(".mp4"))
            clips = []
            for video in videos:
                match = video.split("/rally_video/")[0]
                stem = Path(video).stem
                hit = f"{match}/player_hit/{stem}.mp4_player_hit.csv"
                ball = f"{match}/ball_trajectory/{stem}_ball.csv"
                player = f"{match}/bbox_id/{stem}_gtbboxid.csv"
                item = {"video": video, "match": match, "hit_file": hit if hit in names else None,
                        "ball_file": ball if ball in names else None,
                        "player_file": player if player in names else None}
                if hit in names:
                    h = rows(archive, hit)
                    item["hit_rows"] = len(h)
                    item["hits"] = sum(int(r["player_hit"]) > 0 for r in h)
                    item["hit_frames_contiguous_zero_based"] = all(int(r["frame"]) == i for i, r in enumerate(h))
                    item["hit_classes"] = dict(Counter(r["player_hit"] for r in h))
                if ball in names:
                    b = rows(archive, ball)
                    item["ball_rows"] = len(b)
                    item["visible_ball_rows"] = sum(int(r["Visibility"]) == 1 for r in b)
                    item["ball_frames_contiguous_zero_based"] = all(int(r["Frame"]) == i for i, r in enumerate(b))
                    if hit in names:
                        visible = {int(r["Frame"]) for r in b if int(r["Visibility"]) == 1}
                        hit_frames = [int(r["frame"]) for r in h if int(r["player_hit"]) > 0]
                        item["visible_ball_at_hit"] = sum(f in visible for f in hit_frames)
                clips.append(item)
            result[domain] = {"videos": len(videos), "matches": len(set(c["match"] for c in clips)),
                              "paired_hit_ball_videos": sum(bool(c["hit_file"] and c["ball_file"]) for c in clips),
                              "hits": sum(c.get("hits", 0) for c in clips),
                              "visible_ball_at_hit": sum(c.get("visible_ball_at_hit", 0) for c in clips),
                              "clips": clips}
            print(domain, {k: v for k, v in result[domain].items() if k != "clips"}, flush=True)
    args.output.write_text(json.dumps({"protocol": "public_badminton_hit_gt_freeze_2026-09-24.json",
                                      "domains": result}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
