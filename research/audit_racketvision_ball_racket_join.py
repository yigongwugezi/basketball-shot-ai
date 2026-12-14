"""Join pinned RacketVision train ball labels with racket annotation filenames."""

import csv
import io
import json
import re
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from audit_racketvision import REVISION, SPORTS, get


OUTPUT = Path(__file__).with_name("racketvision_ball_racket_join_train_2026-09-21.json")
TREE_BASE = ("https://huggingface.co/api/datasets/linfeng302/RacketVision/tree/"
             + REVISION + "/")


def tree_entries(sport):
    url = TREE_BASE + sport + "/all?recursive=true&limit=1000"
    entries = []
    pages = 0
    while url:
        with urlopen(url, timeout=60) as response:
            entries.extend(json.load(response))
            link = response.headers.get("Link", "")
        next_link = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = next_link.group(1) if next_link else None
        pages += 1
        if pages % 5 == 0:
            print(f"{sport}: {pages} metadata pages", flush=True)
    return entries, pages


def ball_rows(item):
    sport, match, rally = item
    text = get(f"{sport}/all/{match}/csv/{rally}_ball.csv")
    return item, list(csv.DictReader(io.StringIO(text)))


def main():
    selected = [(sport, match, rally)
                for sport in SPORTS
                for match, rally in json.loads(get(f"{sport}/info/train.json"))]
    selected_set = set(selected)
    info = json.loads(get("annotations/dataset_info.json"))
    clip_lengths = {(item["sport"], item["match_id"], item["round_id"]): item["frame_number"]
                    for item in info["clips"]}
    racket = defaultdict(set)
    unparseable = []
    pages = {}
    zero_byte_files = 0
    duplicate_frame_names = []
    for sport in SPORTS:
        entries, pages[sport] = tree_entries(sport)
        for entry in entries:
            path = entry["path"]
            if "/racket/" not in path or entry["type"] != "file":
                continue
            parts = path.split("/")
            if len(parts) != 6:
                unparseable.append(path)
                continue
            key = (parts[0], parts[2], parts[4])
            if key not in selected_set:
                continue
            match = re.fullmatch(r"(\d+)\.json", parts[5])
            if not match:
                unparseable.append(path)
                continue
            frame = int(match.group(1))
            if frame in racket[key]:
                duplicate_frame_names.append(path)
            racket[key].add(frame)
            zero_byte_files += entry.get("size") == 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        ball = dict(pool.map(ball_rows, selected))
    clips = {}
    source_totals = defaultdict(lambda: defaultdict(int))
    for key in selected:
        sport, match, rally = key
        rows = ball[key]
        visible = {int(row["Frame"]) for row in rows if row["Visibility"] == "1"}
        invisible = {int(row["Frame"]) for row in rows if row["Visibility"] == "0"}
        if len(visible | invisible) != len(rows):
            raise ValueError(f"Unexpected or duplicate ball frame: {key}")
        racket_frames = racket[key]
        outside = sorted(frame for frame in racket_frames
                         if frame < 0 or frame >= clip_lengths[key])
        clip = {"ball_labeled_frames": len(rows), "ball_visible_frames": len(visible),
                "ball_invisible_frames": len(invisible), "racket_json_frames": len(racket_frames),
                "ball_and_racket_frames": len((visible | invisible) & racket_frames),
                "visible_ball_and_racket_frames": len(visible & racket_frames),
                "invisible_ball_and_racket_frames": len(invisible & racket_frames),
                "racket_frames_outside_clip": outside}
        clips["/".join(key)] = clip
        totals = source_totals[(sport, match)]
        for name, value in clip.items():
            if isinstance(value, int):
                totals[name] += value
        totals["clips"] += 1
    sports = {}
    for sport in SPORTS:
        members = [value for (member_sport, _), value in source_totals.items()
                   if member_sport == sport]
        totals = {name: sum(member[name] for member in members)
                  for name in ("clips", "ball_labeled_frames", "ball_visible_frames",
                               "ball_invisible_frames", "racket_json_frames",
                               "ball_and_racket_frames", "visible_ball_and_racket_frames",
                               "invisible_ball_and_racket_frames")}
        ratios = [member["visible_ball_and_racket_frames"] / member["ball_visible_frames"]
                  for member in members if member["ball_visible_frames"]]
        totals.update({"train_matches": len(members),
                       "matches_with_zero_visible_ball_racket_overlap": sum(
                           member["visible_ball_and_racket_frames"] == 0 for member in members),
                       "source_median_visible_overlap_fraction": statistics.median(ratios),
                       "source_min_visible_overlap_fraction": min(ratios),
                       "source_max_visible_overlap_fraction": max(ratios)})
        sports[sport] = totals
    result = {"revision": REVISION, "metadata_pages": pages, "train_clips": len(selected),
              "zero_byte_racket_json_files": zero_byte_files,
              "duplicate_racket_frame_names": duplicate_frame_names,
              "unparseable_train_racket_paths": unparseable,
              "sports": sports,
              "sources": {"/".join(key): dict(value) for key, value in sorted(source_totals.items())},
              "clips": clips}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sports, indent=2))


if __name__ == "__main__":
    main()
