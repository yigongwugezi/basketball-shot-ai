"""Count RacketVision ball evaluation frames with GT-substituted racket poses."""

import csv
import json
from pathlib import Path

root = Path(r"local/workspace/research_tmp/racketvision_train_probe/badminton")
val_labels = Path(r"local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
matches = ("match2", "match3", "match4", "match144", "match151", "match153", "match154", "match173")
totals = [0, 0, 0]

for match in matches:
    merged = json.loads((root / "merged_racket" / match / "000" / "result.json").read_text())
    label_path = (
        root / "all" / match / "csv" / "000_ball.csv"
        if match in matches[:3]
        else val_labels / f"{match}_000_ball.csv"
    )
    with label_path.open(newline="") as f:
        labels = list(csv.DictReader(f))
    pose_gt = {
        frame_idx
        for frame_idx, poses in enumerate(merged)
        if any(pose.get("bbox_score") == 1.0 for pose in poses)
    }
    ball_frames = {int(row["Frame"]) for row in labels}
    overlap = sorted(ball_frames & pose_gt)
    print(match, "ball_labels", len(ball_frames), "pose_gt", len(pose_gt), "overlap", overlap)
    totals[0] += len(ball_frames)
    totals[1] += len(pose_gt)
    totals[2] += len(overlap)

print("totals ball_labels, pose_gt, overlap", totals)
