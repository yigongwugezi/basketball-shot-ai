"""Verify extracted public badminton frames against the CSV rows WASB consumes."""

import csv
import json
from pathlib import Path


root = Path("local/research/WASB_BADMINTON_DEV_20261003/datasets/badminton")
output = {}
for match in ("match7", "match10"):
    match_dir = root / match
    clips = {}
    for label_file in sorted((match_dir / "csv").glob("*_ball.csv")):
        name = label_file.name.removesuffix("_ball.csv")
        labels = list(csv.DictReader(label_file.open(encoding="utf-8-sig")))
        frames = sorted((match_dir / "frame" / name).glob("*.png"))
        if not frames:
            continue
        complete = len(frames) >= len(labels)
        if complete:
            assert all(frames[i].name == f"{i:05d}.png" for i in range(len(labels))), name
            assert all(int(row["Frame"]) == i for i, row in enumerate(labels)), name
        clips[name] = {"csv_rows": len(labels), "png_frames": len(frames),
                       "complete_for_wasb": complete, "extra_video_frames": max(0, len(frames) - len(labels))}
    output[match] = clips

path = Path("local/research/WASB_BADMINTON_DEV_20261003/dev_frame_alignment.json")
path.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(json.dumps(output, indent=2))
