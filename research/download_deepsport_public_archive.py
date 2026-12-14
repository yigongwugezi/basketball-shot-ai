"""Freeze and inventory the public DeepSport basketball-instants Kaggle archive."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import requests


PROFILES = {
    "initial": ("gabrielvanzandycke/deepsport-dataset", 8, "deepsport-v8.zip",
                "DEEPSPORT_PUBLIC_ARCHIVE_INVENTORY_2026-09-21.json"),
    "ballistic": ("gabrielvanzandycke/ballistic-raw-sequences", 4, "ballistic-raw-sequences-v4.zip",
                  "DEEPSPORT_BALLISTIC_ARCHIVE_INVENTORY_2026-09-21.json"),
}
DOWNLOADS = Path(r"local/data/public_data/downloads/deepsport")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES, nargs="?", default="initial")
    args = parser.parse_args()
    dataset, version, archive_name, summary_name = PROFILES[args.profile]
    archive_path = DOWNLOADS / archive_name
    summary_path = Path(__file__).parent / summary_name
    metadata = requests.get(f"https://www.kaggle.com/api/v1/datasets/view/{dataset}", timeout=30).json()
    if metadata["currentVersionNumber"] != version:
        raise ValueError("published Kaggle version changed; review before downloading")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        temporary = archive_path.with_suffix(".zip.part")
        with requests.get(f"https://www.kaggle.com/api/v1/datasets/download/{dataset}",
                          stream=True, timeout=120) as response:
            response.raise_for_status()
            expected = int(response.headers["Content-Length"])
            written = 0
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                    output.write(chunk)
                    written += len(chunk)
                    if written // (256 * 1024 * 1024) != (written - len(chunk)) // (256 * 1024 * 1024):
                        print(f"downloaded {written:,}/{expected:,}", flush=True)
        if written != expected:
            raise ValueError(f"truncated archive: {written}/{expected}")
        temporary.replace(archive_path)
    digest = hashlib.sha256()
    with archive_path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    with zipfile.ZipFile(archive_path) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        source_files = Counter(item.filename.split("/")[0] for item in files)
        suffixes = Counter(Path(item.filename).suffix.lower() for item in files)
        annotations = [item.filename for item in files if item.filename.endswith(".json")]
        examples = annotations[:3]
    result = {
        "dataset": dataset,
        "version": version,
        "metadata_total_bytes": metadata["totalBytes"],
        "metadata_license_name": metadata["licenseName"],
        "archive": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": digest.hexdigest(),
        "file_count": len(files),
        "file_suffix_counts": dict(suffixes),
        "top_level_source_counts": dict(source_files),
        "annotation_count": len(annotations),
        "annotation_examples": examples,
    }
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
