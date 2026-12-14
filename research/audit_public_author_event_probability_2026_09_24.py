"""Frozen author GRU posterior versus human ball availability and BallTrack errors."""

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUT = Path(__file__).with_name("public_author_event_probability_audit_2026-09-24.json")
resolution = {r["video"]: r["resolution"] for group in json.loads(
    Path(__file__).with_name("public_badminton_hit_video_alignment_2026-09-24.json").read_text()
).values() for r in group}


def auc(rows, label):
    yes = [r["event_score"] for r in rows if r[label]]
    no = [r["event_score"] for r in rows if not r[label]]
    return None if not yes or not no else sum((a > b) + .5 * (a == b)
                                              for a in yes for b in no) / (len(yes) * len(no))


records = []
with zipfile.ZipFile(ROOT / "domain_probs.zip") as probabilities:
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
            for hit_path in sorted(p for p in archive.namelist() if "/player_hit/" in p and p.endswith(".csv")):
                match, suffix = hit_path.split("/player_hit/")
                stem = suffix.removesuffix(".mp4_player_hit.csv")
                video = f"{match}/rally_video/{stem}.mp4"
                ball_path = f"{match}/ball_trajectory/{stem}_ball.csv"
                if video not in resolution or ball_path not in archive.namelist():
                    continue
                hits = list(csv.DictReader(io.StringIO(archive.read(hit_path).decode("utf-8-sig"))))
                balls = {int(r["Frame"]): r for r in csv.DictReader(io.StringIO(
                    archive.read(ball_path).decode("utf-8-sig")))}
                base = f"domain_probs/{match}/{stem}"
                names = [base + "_probs.npy"] if domain == "am_singles" else [
                    base + f"_pair{i}_probs.npy" for i in (1, 2)]
                scores = [1 - np.load(io.BytesIO(probabilities.read(name)))[:, 0] for name in names]
                pred = json.loads((ROOT / "video_qa" / match / f"{stem}_balltrack.json").read_text())["predictions"]
                width, height = resolution[video]
                for hit in hits:
                    if int(hit["player_hit"]) <= 0:
                        continue
                    frame = int(hit["frame"])
                    if frame not in balls or not all(13 <= frame < len(s) + 13 for s in scores):
                        continue
                    gt = balls[frame]
                    visible = int(gt["Visibility"]) == 1
                    point = pred[frame]
                    reported = point["x"] is not None
                    error = None if not (reported and visible) else float(np.hypot(
                        point["x"] * width / 1920 - float(gt["X"]),
                        point["y"] * height / 1080 - float(gt["Y"])))
                    records.append({"match": match, "video": video, "frame": frame,
                                    "visible": visible, "reported": reported,
                                    "correct": bool(error is not None and error <= 10),
                                    "event_score": max(float(s[frame - 13]) for s in scores),
                                    "heatmap": point["heatmap_max"] if reported else None})

by_match = defaultdict(list)
for record in records:
    by_match[record["match"]].append(record)
result = {"protocol": "Author frozen GRU probability at published hit frame minus 13-frame window offset; doubles max across two pairs; same four observed public matches; exploratory, no thresholds trained",
          "total_hits": len(records), "per_match": {}}
for match, rows in sorted(by_match.items()):
    reported = [r for r in rows if r["reported"]]
    entry = {"hits": len(rows), "visible": sum(r["visible"] for r in rows),
             "reported": len(reported), "correct_reported": sum(r["correct"] for r in reported),
             "event_auc_visible": auc(rows, "visible"), "event_auc_correct_reported": auc(reported, "correct"),
             "selection": {}}
    for fraction in (.5, .75):
        k = round(len(reported) * fraction)
        ranked = {name: sorted(reported, key=lambda r: (-score(r), r["video"], r["frame"]))[:k]
                  for name, score in {"heatmap": lambda r: r["heatmap"],
                                      "event_times_heatmap": lambda r: r["event_score"] * r["heatmap"]}.items()}
        entry["selection"][str(fraction)] = {name: {"accepted": k, "correct": sum(r["correct"] for r in selected)}
                                             for name, selected in ranked.items()}
    result["per_match"][match] = entry
for fraction in (.5, .75):
    result[str(fraction)] = {name: {"accepted": sum(v["selection"][str(fraction)][name]["accepted"] for v in result["per_match"].values()),
                                      "correct": sum(v["selection"][str(fraction)][name]["correct"] for v in result["per_match"].values())}
                             for name in ("heatmap", "event_times_heatmap")}
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"total_hits": result["total_hits"], "per_match": result["per_match"],
                  "50%": result["0.5"], "75%": result["0.75"]}, indent=2))
