"""Stage two already public BlurBall clips and midpoint labels on the research USB."""

import csv
import hashlib
import json
import shutil
import zipfile
from io import StringIO
from pathlib import Path


SOURCE = Path(r"local/data/public_data/downloads/blurball_public_audit_20260928")
ZIP = Path(r"local/research/BLURBALL_AUDIT_20261004/all_csv_midpoint_annotations.zip")
ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/blurball_dark_cross_author")
GAMES = (22, 23)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    (ROOT / "videos").mkdir(parents=True, exist_ok=True)
    (ROOT / "labels").mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(ZIP) as archive:
        for game in GAMES:
            name = f"game{game}_001"
            original = SOURCE / "test_videos" / str(game) / "001.mp4"
            video = ROOT / "videos" / f"{name}.mp4"
            if not video.exists():
                shutil.copyfile(original, video)
            assert checksum(video) == checksum(original)
            rows = list(csv.DictReader(StringIO(archive.read(f"all_csv_annotations/{game}_csv_001.csv").decode("utf-8-sig"))))
            kept = [row for row in rows if int(row["Frame"]) >= 3]
            assert len(rows) - len(kept) == 3
            label = ROOT / "labels" / f"{name}_ball.csv"
            with label.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(kept)
            manifest.append({"name": name, "video": str(video), "video_bytes": video.stat().st_size,
                             "video_sha256": checksum(video), "label": str(label),
                             "source_rows": len(rows), "scored_rows": len(kept), "label_sha256": checksum(label)})
    output = ROOT / "manifest.json"
    output.write_text(json.dumps({"source": str(SOURCE), "midpoint_zip": str(ZIP),
                                  "games": manifest}, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
