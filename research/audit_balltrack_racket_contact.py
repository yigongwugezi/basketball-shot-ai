"""Describe ball errors versus racket proximity without using GT-substituted poses."""

import csv
import json
from math import dist
from pathlib import Path

root = Path(r"local/workspace/research_tmp/racketvision_train_probe")
probe = Path(r"local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004")
val_labels = Path(r"local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
matches = ("match2", "match3", "match4", "match144", "match151", "match153", "match154", "match173")

def rows(path):
    with path.open(newline="") as f:
        return {int(row["Frame"]): row for row in csv.DictReader(f)}

for match in matches:
    train = match in matches[:3]
    label_path = (
        root / "badminton" / "all" / match / "csv" / "000_ball.csv"
        if train else val_labels / f"{match}_000_ball.csv"
    )
    pred_path = (
        root / "balltrack" / f"{match}_000_balltrack_aligned.csv"
        if train else probe / f"{match}_000_balltrack_aligned.csv"
    )
    gt = rows(label_path)
    pred = rows(pred_path)
    poses = json.loads(
        (root / "badminton" / "merged_racket" / match / "000" / "result.json").read_text()
    )
    summary = {
        "visible_clean": 0,
        "correct": 0,
        "failed": 0,
        "unreported": 0,
        "correct_near_50": 0,
        "failed_near_50": 0,
        "unreported_near_50": 0,
        "excluded_pose_gt": 0,
    }
    miss_rows = []
    for frame, label in gt.items():
        if frame >= len(poses):
            continue
        if any(pose.get("bbox_score") == 1.0 for pose in poses[frame]):
            summary["excluded_pose_gt"] += 1
            continue
        if int(label["Visibility"]) != 1:
            continue
        xy = (float(label["X"]), float(label["Y"]))
        racket_points = [
            tuple(map(float, point))
            for pose in poses[frame]
            for point, score in zip(pose["keypoints"], pose["keypoint_scores"])
            if float(score) >= 0.2
        ]
        nearest = min((dist(xy, point) for point in racket_points), default=float("inf"))
        p = pred[frame]
        pxy = (float(p["X"]), float(p["Y"]))
        unreported = pxy == (0.0, 0.0)
        correct = not unreported and dist(xy, pxy) < 4.0
        summary["visible_clean"] += 1
        group = "correct" if correct else "failed"
        summary[group] += 1
        summary[f"{group}_near_50"] += nearest < 50
        if unreported:
            summary["unreported"] += 1
            summary["unreported_near_50"] += nearest < 50
        if not correct:
            miss_rows.append([frame, round(nearest, 1) if nearest < float("inf") else None, unreported])
    print(match, summary, "misses", miss_rows)
