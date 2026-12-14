"""Download and inventory the three official public badminton-hit datasets."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import requests


IDS = {"pro": "17H4p4e5nDutJzGWt2dqurrRzVXsfoOE1",
       "am_singles": "1oXeQhJmD5UfBElHVwIsgwlLZ6kFJuZTh",
       "am_doubles": "14FOLegDDxgJi5WWeBs0Ok8VQvdZYbZJx"}


def fetch(name, file_id, path):
    if path.exists():
        return
    session = requests.Session()
    response = session.get("https://drive.google.com/uc",
                           params={"export": "download", "id": file_id}, timeout=60)
    response.raise_for_status()
    uuid = re.search(r'name="uuid" value="([^"]+)"', response.text)
    if not uuid:
        raise ValueError(f"No public archive confirmation token: {name}")
    with session.get("https://drive.usercontent.google.com/download",
                     params={"id": file_id, "export": "download", "confirm": "t", "uuid": uuid.group(1)},
                     stream=True, timeout=120) as download:
        download.raise_for_status()
        if "zip" not in download.headers.get("Content-Type", "") and "octet-stream" not in download.headers.get("Content-Type", ""):
            raise ValueError((name, download.headers.get("Content-Type")))
        with path.open("wb") as output:
            for chunk in download.iter_content(1 << 20):
                output.write(chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    archive_rows = {}
    for name, file_id in IDS.items():
        path = args.dir / f"{name}.zip"
        fetch(name, file_id, path)
        checksum = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                checksum.update(chunk)
        digest = checksum.hexdigest()
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            files = [info for info in archive.infolist() if not info.is_dir()]
        archive_rows[name] = {"google_drive_id": file_id, "bytes": path.stat().st_size,
                              "sha256": digest, "crc_first_bad": bad,
                              "files": len(files),
                              "extensions": dict(Counter(Path(f.filename).suffix.lower() for f in files)),
                              "sample_paths": [f.filename for f in files[:40]]}
        print(name, archive_rows[name]["bytes"], len(files), bad, flush=True)
    args.output.write_text(json.dumps({"protocol": "public_badminton_hit_gt_freeze_2026-09-24.json",
                                      "archives": archive_rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
