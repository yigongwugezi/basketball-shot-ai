"""Exploratory match-held-out contact-position ranking on public videos."""

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
QA = json.loads((Path(__file__).parent / "public_badminton_hit_video_alignment_2026-09-24.json").read_text())
RESOLUTION = {row["video"]: row["resolution"] for group in QA.values() for row in group}
OUT = Path(__file__).parent / "public_contact_selectivity_pilot_2026-09-24.json"


def rows(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


records = []
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        names = set(archive.namelist())
        for hit_path in sorted(p for p in names if "/player_hit/" in p and p.endswith(".csv")):
            match, suffix = hit_path.split("/player_hit/")
            stem = suffix.removesuffix(".mp4_player_hit.csv")
            ball_path = f"{match}/ball_trajectory/{stem}_ball.csv"
            pred_path = ROOT / "video_qa" / match / f"{stem}_balltrack.json"
            video_path = f"{match}/rally_video/{stem}.mp4"
            if ball_path not in names or not pred_path.exists():
                continue
            ball = {int(r["Frame"]): r for r in rows(archive, ball_path)}
            pred = json.loads(pred_path.read_text())["predictions"]
            width, height = RESOLUTION[video_path]
            for hit in rows(archive, hit_path):
                if int(hit["player_hit"]) <= 0:
                    continue
                frame = int(hit["frame"])
                label, current = ball[frame], pred[frame]
                if current["x"] is None:
                    continue
                support = [pred[j]["x"] is not None for j in range(max(0, frame - 2), min(len(pred), frame + 3)) if j != frame]
                left = pred[frame - 2] if frame >= 2 else None
                right = pred[frame + 2] if frame + 2 < len(pred) else None
                if left and right and left["x"] is not None and right["x"] is not None:
                    residual = math.hypot((current["x"] - (left["x"] + right["x"]) / 2) / 1920,
                                          (current["y"] - (left["y"] + right["y"]) / 2) / 1080)
                else:
                    residual = 1.0
                visible = int(label["Visibility"]) == 1
                error = math.hypot(current["x"] * width / 1920 - float(label["X"]),
                                   current["y"] * height / 1080 - float(label["Y"])) if visible else None
                records.append({"match": match, "video": video_path, "frame": frame,
                                "correct": bool(visible and error <= 10), "visible": visible,
                                "features": [current["heatmap_max"], sum(support) / 4, residual],
                                "error": error})

matches = sorted({r["match"] for r in records})
results = {}
for heldout in matches:
    train = [r for r in records if r["match"] != heldout]
    test = [r for r in records if r["match"] == heldout]
    X = np.array([r["features"] for r in train])
    y = np.array([r["correct"] for r in train])
    mean, scale = X.mean(axis=0), X.std(axis=0).clip(min=1e-6)
    design = np.column_stack([np.ones(len(train)), (X - mean) / scale])
    weights = np.linalg.solve(design.T @ design + np.diag([0, .1, .1, .1]), design.T @ y)
    learned = np.column_stack([np.ones(len(test)),
                               (np.array([r["features"] for r in test]) - mean) / scale]) @ weights
    scores = {"heatmap": [r["features"][0] for r in test],
              "temporal_consistency": [-r["features"][2] for r in test],
              "leave_one_match_out_linear": learned.tolist()}
    # Same per-match accepted count; ranking alone differs. No test-set threshold fitting.
    results[heldout] = {"reported": len(test), "correct_at_full": sum(r["correct"] for r in test)}
    for fraction in (.5, .75):
        k = round(len(test) * fraction)
        at = {}
        for name, values in scores.items():
            idx = sorted(range(len(test)), key=lambda i: (-values[i], test[i]["video"], test[i]["frame"]))[:k]
            at[name] = {"accepted": k, "correct": sum(test[i]["correct"] for i in idx),
                        "risk": 1 - sum(test[i]["correct"] for i in idx) / k}
        results[heldout][str(fraction)] = at

summary = {str(fraction): {name: {"correct": sum(results[m][str(fraction)][name]["correct"] for m in matches),
                                   "accepted": sum(results[m][str(fraction)][name]["accepted"] for m in matches),
                                   "match_macro_risk": sum(results[m][str(fraction)][name]["risk"] for m in matches) / len(matches)}
                         for name in ("heatmap", "temporal_consistency", "leave_one_match_out_linear")}
           for fraction in (.5, .75)}
output = {"protocol": "exploratory observed 4-match leave-one-match-out; fixed 50/75% per-match coverage of existing BallTrack reports; GT hit frames given; no event detection", "results": results, "summary": summary}
OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
