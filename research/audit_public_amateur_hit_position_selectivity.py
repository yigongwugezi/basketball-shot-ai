"""Score frozen public BallTrack output at public amateur hit frames."""

import argparse
import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--video-qa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    totals = defaultdict(Counter)
    qa = json.loads(args.video_qa.read_text())
    resolutions = {row["video"]: row["resolution"] for group in qa.values() for row in group}
    thresholds = (0.5, 0.7, 0.9)
    risk = {str(t): defaultdict(Counter) for t in thresholds}
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(args.dir / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            for hit_path in sorted(n for n in names if "/player_hit/" in n and n.endswith(".csv")):
                prefix, file_name = hit_path.split("/player_hit/")
                stem = file_name.removesuffix(".mp4_player_hit.csv")
                ball_path = f"{prefix}/ball_trajectory/{stem}_ball.csv"
                dense_path = args.dir / "video_qa" / prefix / f"{stem}_balltrack.json"
                if ball_path not in names or not dense_path.exists():
                    continue
                ball = {int(row["Frame"]): row for row in rows(archive, ball_path)}
                predictions = json.loads(dense_path.read_text())["predictions"]
                assert all(p["frame"] == i for i, p in enumerate(predictions))
                width, height = resolutions[f"{prefix}/rally_video/{stem}.mp4"]
                for hit in rows(archive, hit_path):
                    if int(hit["player_hit"]) <= 0:
                        continue
                    frame = int(hit["frame"])
                    label, prediction = ball[frame], predictions[frame]
                    visible = int(label["Visibility"]) == 1
                    reported = prediction["x"] is not None
                    count = totals[prefix]
                    count["hits"] += 1
                    if visible:
                        count["visible_hits"] += 1
                        if reported:
                            count["visible_reported"] += 1
                            error = math.hypot(prediction["x"] * width / 1920 - float(label["X"]),
                                               prediction["y"] * height / 1080 - float(label["Y"]))
                            count["visible_reported_within10" if error <= 10 else "visible_reported_wrong10"] += 1
                        else:
                            count["visible_rejected"] += 1
                    else:
                        count["invisible_hits"] += 1
                        count["invisible_reported" if reported else "invisible_rejected"] += 1
                    for threshold in thresholds:
                        at = risk[str(threshold)][prefix]
                        accepted = reported and prediction["heatmap_max"] > threshold
                        at["hits"] += 1
                        if visible:
                            at["visible_hits"] += 1
                        if accepted:
                            at["accepted"] += 1
                            if visible:
                                at["correct_visible_within10" if error <= 10 else "wrong_visible_over10"] += 1
                            else:
                                at["invisible_accepted"] += 1
                        elif visible:
                            at["visible_rejected"] += 1
    summary = dict(sum(totals.values(), Counter()))
    result = {"protocol": "frozen BallTrack 4-frame heatmap>0.5; resize 1920x1080 to source; descriptive hit-only audit",
              "source": "author CSV Visibility and player_hit; public video prediction JSON",
              "per_match": {k: dict(v) for k, v in totals.items()}, "summary": summary,
              "risk_coverage_protocol": "public_amateur_hit_risk_coverage_freeze_2026-09-24.json",
              "risk_coverage": {t: {"per_match": {k: dict(v) for k, v in matches.items()},
                                    "summary": dict(sum(matches.values(), Counter()))}
                                for t, matches in risk.items()}}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
