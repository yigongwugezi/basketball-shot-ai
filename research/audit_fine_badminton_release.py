"""Audit labels and front-of-file MP4 metadata in public Fine-Badminton v1.0."""

import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2

from inspect_vnl_zip import RangeReader

ROOT = Path(__file__).parent
DATA = Path("local/data/public_data/downloads/fine_badminton_public_audit_20260927")
URL = "https://zenodo.org/api/records/20292976/files/Fine-Badminton.zip/content"

rows = []
with zipfile.ZipFile(RangeReader(URL)) as archive:
    members = {Path(x.filename).stem: x for x in archive.infolist() if x.filename.endswith(".mp4")}
    for path in sorted(DATA.glob("*_dataframe.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            events = list(csv.DictReader(f))
        stem = path.stem.removesuffix("_dataframe")
        video = members[stem]
        prefix = DATA / f"prefix_{len(rows):02d}.mp4"
        prefix.write_bytes(archive.open(video).read(3_000_000))
        cap = cv2.VideoCapture(str(prefix))
        assert cap.isOpened(), f"Cannot read MP4 metadata: {video.filename}"
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        labels = Counter(e["label"] for e in events)
        locations = Counter(e["location"] for e in events)
        start = [int(e["start"]) for e in events]
        end = [int(e["end"]) for e in events]
        triples = [(e["start"], e["end"], e["label"]) for e in events]
        row = {
            "match": stem,
            "events": len(events),
            "video_mp4_bytes": video.file_size,
            "video_fps_from_moov": fps,
            "video_frames_from_moov": frames,
            "min_start": min(start),
            "max_end": max(end),
            "end_exceeds_video": sum(x > frames for x in end),
            "start_after_end": sum(s > e for s, e in zip(start, end)),
            "duplicate_start_end_label": len(events) - len(set(triples)),
            "labels": labels,
            "locations": locations,
            "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        rows.append(row)
        print(stem[:45], "events", len(events), "frames", frames, "fps", fps, "labels", len(labels), flush=True)

all_labels = Counter()
for row in rows:
    all_labels.update(row["labels"])
result = {
    "protocol": "FINE_BADMINTON_PUBLIC_AUDIT_FREEZE_2026-09-27.md",
    "source": URL,
    "matches": len(rows),
    "events": sum(r["events"] for r in rows),
    "video_frames": sum(r["video_frames_from_moov"] for r in rows),
    "raw_unique_labels": len(all_labels),
    "non_ascii_label_events": sum(v for k, v in all_labels.items() if not k.isascii()),
    "rows": rows,
}
out = ROOT / "fine_badminton_public_release_audit_2026-09-27.json"
out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print("summary", {k: result[k] for k in ("matches", "events", "video_frames", "raw_unique_labels", "non_ascii_label_events")}, flush=True)
print("saved", out)
