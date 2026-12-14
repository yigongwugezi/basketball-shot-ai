"""Audit the public TrackNetV2 release without treating rallies as independent matches."""

import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2


ARCHIVE = Path(r"local/data/public_data/downloads/Shuttlecock-Trajectory-Dataset.zip")
EXTRACTED = ARCHIVE.with_suffix("")
OUT = Path(__file__).with_name("tracknetv2_public_archive_audit_2026-09-24.json")

matches = defaultdict(Counter)
issues = []
with zipfile.ZipFile(ARCHIVE) as archive:
    names = set(archive.namelist())
    for name in sorted(n for n in names if n.endswith("_ball.csv")):
        split, match, _, filename = name.split("/")
        video = f"{split}/{match}/video/{filename.removesuffix('_ball.csv')}.mp4"
        if video not in names:
            issues.append([name, "missing video"])
            continue
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open(name), encoding="utf-8-sig")))
        frames = [int(row["Frame"]) for row in rows]
        if frames != list(range(len(rows))):
            issues.append([name, "noncontinuous frame indices"])
        capture = cv2.VideoCapture(str(EXTRACTED / video))
        video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        c = matches[f"{split}/{match}"]
        c["rallies"] += 1
        c["labeled_frames"] += len(rows)
        c["video_frames"] += video_frames
        c["visible"] += sum(row["Visibility"] == "1" for row in rows)
        c["unavailable"] += sum(row["Visibility"] == "0" for row in rows)
        c["unequal_rallies"] += video_frames != len(rows)
        if video_frames != len(rows):
            issues.append([name, "video_label_length", len(rows), video_frames])
        if (width, height) != (1280, 720):
            issues.append([name, "resolution", width, height])

result = {
    "source": "https://github.com/AnInsomniacy/tracknet-series-pytorch/releases/tag/dataset-v1.0.0",
    "independent_unit": "match folder; rallies from the same match are not independent",
    "splits": {},
    "match_count": len(matches),
    "rally_count": sum(c["rallies"] for c in matches.values()),
    "labeled_frames": sum(c["labeled_frames"] for c in matches.values()),
    "issues": issues,
    "per_match": {key: dict(value) for key, value in sorted(matches.items())},
}
for split in ("Amateur", "Professional", "Test"):
    selected = [c for key, c in matches.items() if key.startswith(split + "/")]
    result["splits"][split] = {
        "matches": len(selected),
        **dict(sum(selected, Counter())),
    }
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({key: value for key, value in result.items() if key != "per_match"}, indent=2))
