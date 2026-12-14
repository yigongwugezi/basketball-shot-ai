"""Resume interrupted official-style PNG extraction for specified public clips."""

import csv
import sys
from pathlib import Path

import cv2


root = Path("local/research/WASB_BADMINTON_DEV_20261003/datasets/badminton")
match = sys.argv[1]
for clip in sys.argv[2:]:
    video = root / match / "video" / f"{clip}.mp4"
    frames = root / match / "frame" / clip
    labels = root / match / "csv" / f"{clip}_ball.csv"
    assert video.is_file() and labels.is_file()
    frames.mkdir(parents=True, exist_ok=True)
    existing = sorted(frames.glob("*.png"))
    assert all(p.name == f"{i:05d}.png" for i, p in enumerate(existing)), clip
    n_labels = sum(1 for _ in csv.DictReader(labels.open(encoding="utf-8-sig")))
    if len(existing) >= n_labels:
        print(clip, "already complete for official WASB labels", len(existing), flush=True)
        continue

    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened(), video
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= len(existing):
            assert cv2.imwrite(str(frames / f"{i:05d}.png"), frame), (clip, i)
        i += 1
    cap.release()
    assert i >= n_labels, (clip, i, n_labels)
    print(clip, "video_frames", i, "csv_rows", n_labels, "resumed_from", len(existing), flush=True)
