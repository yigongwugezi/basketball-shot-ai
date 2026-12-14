"""Audit complementary public hit positions from official TrackNetV3 and BallTrack."""

import csv
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
OUT = HERE / "public_tracknetv3_balltrack_union_2026-09-24.json"
RESOLUTION = {row["video"]: row["resolution"] for group in json.loads(
    (HERE / "public_badminton_hit_video_alignment_2026-09-24.json").read_text()
).values() for row in group}


def rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def correct(point, truth):
    return (point is not None and truth["Visibility"] == "1" and
            math.hypot(point[0] - float(truth["X"]), point[1] - float(truth["Y"])) <= 10)


result = {"protocol": "All 18 public kwyoke hit-labeled rallies; official raw TrackNetV3 vs frozen BallTrack, same original-resolution 10px GT-hit frames; match independent unit; oracle is upper bound, not a method",
          "matches": {}}
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        for hit_path in sorted(n for n in archive.namelist() if "/player_hit/" in n and n.endswith(".csv")):
            prefix, filename = hit_path.split("/player_hit/")
            match = prefix.split("/")[1]
            stem = filename.removesuffix(".mp4_player_hit.csv")
            hits = [int(row["frame"]) for row in rows(archive, hit_path)
                    if int(row["player_hit"]) > 0]
            if not hits:
                continue
            truth = {int(row["Frame"]): row for row in rows(
                archive, f"{prefix}/ball_trajectory/{stem}_ball.csv")}
            raw_path = (ROOT / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv")
            if not raw_path.exists():
                raw_path = ROOT / "tracknetv3_eval" / match / f"{stem}_raw_ball.csv"
            raw = list(csv.DictReader(raw_path.open(newline="", encoding="utf-8-sig")))
            balltrack = json.loads((ROOT / "video_qa" / prefix / f"{stem}_balltrack.json").read_text())["predictions"]
            width, height = RESOLUTION[f"{prefix}/rally_video/{stem}.mp4"]
            count = Counter()
            for frame in hits:
                if frame not in truth or frame >= min(len(raw), len(balltrack)):
                    count["excluded_unaligned"] += 1
                    continue
                assert int(raw[frame]["Frame"]) == frame
                gt = truth[frame]
                v3 = raw[frame]
                bt = balltrack[frame]
                v3_point = (float(v3["X"]), float(v3["Y"])) if v3["Visibility"] == "1" else None
                bt_point = (bt["x"] * width / 1920, bt["y"] * height / 1080) if bt["x"] is not None else None
                a, b = correct(v3_point, gt), correct(bt_point, gt)
                chosen = v3_point if v3_point is not None else bt_point
                count["hits"] += 1
                count["gt_position_available"] += gt["Visibility"] == "1"
                count["v3_report"] += v3_point is not None
                count["bt_report"] += bt_point is not None
                count["v3_correct"] += a
                count["bt_correct"] += b
                count["both_correct"] += a and b
                count["v3_only_correct"] += a and not b
                count["bt_only_correct"] += b and not a
                count["union_oracle_correct"] += a or b
                count["v3_then_bt_report"] += chosen is not None
                count["v3_then_bt_correct"] += correct(chosen, gt)
                count["v3_then_bt_report_no_gt"] += chosen is not None and gt["Visibility"] == "0"
            result["matches"].setdefault(match, Counter()).update(count)

result["matches"] = {key: dict(value) for key, value in sorted(result["matches"].items())}
result["total"] = dict(sum((Counter(value) for value in result["matches"].values()), Counter()))
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
