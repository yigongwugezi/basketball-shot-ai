"""Fixed ±4-frame linear repair at public GT hit frames, with visibility truth."""

import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
RESOLUTION = {r["video"]: r["resolution"] for group in json.loads(
    (HERE / "public_badminton_hit_video_alignment_2026-09-24.json").read_text()
).values() for r in group}


def rows(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


def error(point, label, width, height):
    if not point or int(label["Visibility"]) != 1:
        return None
    return math.hypot(point[0] * width / 1920 - float(label["X"]),
                      point[1] * height / 1080 - float(label["Y"]))


counts = defaultdict(Counter)
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        names = set(archive.namelist())
        for hit_path in sorted(p for p in names if "/player_hit/" in p and p.endswith(".csv")):
            match, suffix = hit_path.split("/player_hit/")
            stem = suffix.removesuffix(".mp4_player_hit.csv")
            ball_path = f"{match}/ball_trajectory/{stem}_ball.csv"
            video = f"{match}/rally_video/{stem}.mp4"
            pred_path = ROOT / "video_qa" / match / f"{stem}_balltrack.json"
            if ball_path not in names or video not in RESOLUTION or not pred_path.exists():
                continue
            labels = {int(r["Frame"]): r for r in rows(archive, ball_path)}
            pred = json.loads(pred_path.read_text())["predictions"]
            width, height = RESOLUTION[video]
            for hit in rows(archive, hit_path):
                if int(hit["player_hit"]) <= 0:
                    continue
                frame = int(hit["frame"])
                if frame not in labels or frame >= len(pred):
                    continue
                label = labels[frame]
                visible = int(label["Visibility"]) == 1
                current = pred[frame]
                point = None if current["x"] is None else (current["x"], current["y"])
                c = counts[match]
                c["hits"] += 1
                c["visible_hits"] += visible
                if point is not None:
                    c["detector_reports"] += 1
                    c["detector_correct"] += error(point, label, width, height) <= 10 if visible else 0
                    c["detector_reports_invisible"] += not visible
                    continue
                left = next((j for j in range(frame - 1, max(-1, frame - 5), -1)
                             if j >= 0 and pred[j]["x"] is not None), None)
                right = next((j for j in range(frame + 1, min(len(pred), frame + 5))
                              if pred[j]["x"] is not None), None)
                if left is None or right is None:
                    c["unrepaired_missing"] += 1
                    continue
                w = (frame - left) / (right - left)
                point = ((1 - w) * pred[left]["x"] + w * pred[right]["x"],
                         (1 - w) * pred[left]["y"] + w * pred[right]["y"])
                c["linear_repairs"] += 1
                c["linear_repairs_visible"] += visible
                c["linear_repairs_correct"] += error(point, label, width, height) <= 10 if visible else 0
                c["linear_reports_invisible"] += not visible

result = {"protocol": "Frozen BallTrack reports; only missing GT hit frames receive linearly interpolated point when both nearest reported neighbors are within four frames; no GT at inference, no threshold fitting; four observed public matches exploratory",
          "per_match": {m: dict(c) for m, c in sorted(counts.items())}}
result["total"] = dict(sum((Counter(c) for c in counts.values()), Counter()))
OUT = HERE / "public_hit_linear_repair_pilot_2026-09-24.json"
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
