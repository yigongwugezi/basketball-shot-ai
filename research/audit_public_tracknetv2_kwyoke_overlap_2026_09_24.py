"""Find byte-identical videos across public TrackNetV2 and kwyoke archives."""

import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path


TRAIN = Path(r"local/data/public_data/downloads/Shuttlecock-Trajectory-Dataset")
KWYOKE = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUT = Path(__file__).with_name("public_tracknetv2_kwyoke_overlap_2026-09-24.json")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1048576):
            h.update(block)
    return h.hexdigest()


train_hashes = defaultdict(list)
for path in TRAIN.rglob("*.mp4"):
    train_hashes[digest(path)].append(str(path.relative_to(TRAIN)))

scored = set()
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(KWYOKE / f"{domain}.zip") as archive:
        for name in archive.namelist():
            if "/player_hit/" not in name or not name.endswith(".csv"):
                continue
            rows = csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig")))
            if any(int(row["player_hit"]) > 0 for row in rows):
                prefix, filename = name.split("/player_hit/")
                match = prefix.split("/")[1]
                stem = filename.removesuffix(".mp4_player_hit.csv")
                scored.add((match, f"{stem}.mp4"))

matches = []
all_paths = list((KWYOKE / "tracknetv3_eval").rglob("*.mp4"))
for path in all_paths:
    same = train_hashes.get(digest(path), [])
    if same:
        matches.append({"kwyoke": str(path.relative_to(KWYOKE / "tracknetv3_eval")),
                        "scored_hit_video": (path.parent.name, path.name) in scored,
                        "tracknetv2": same})

result = {
    "method": "SHA256 of actual extracted MP4 bytes; detects exact duplicates only, not re-encodes or shared original footage",
    "tracknetv2_videos": sum(map(len, train_hashes.values())),
    "tracknetv2_unique_sha256": len(train_hashes),
    "kwyoke_extracted_videos": len(all_paths),
    "kwyoke_scored_hit_videos": len(scored),
    "exact_cross_archive_duplicates": matches,
    "scored_hit_video_exact_duplicates": sum(item["scored_hit_video"] for item in matches),
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
