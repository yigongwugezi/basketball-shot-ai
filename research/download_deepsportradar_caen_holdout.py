"""Fetch only the ten new, published DeepSportRadar CAEN heldout images and calibrations."""

import hashlib
import io
import json
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


HERE = Path(__file__).parent
METADATA = Path(r"local/data/public_data/downloads/deepsport/basketball-instants-dataset-v4-metadata.bin")
ROOT = Path(r"local/data/public_data/downloads/deepsport/deepsportradar-v4-caen24547")
FILE_LIST = json.loads((HERE / "DEEPSPORTRADAR_V4_KAGGLE_FILE_LIST_2026-09-21.json").read_text())
SIZES = {row["name"]: row["bytes"] for row in FILE_LIST["files"]}


def fetch(name):
    target = ROOT / name
    if not target.exists() or target.stat().st_size != SIZES[name]:
        url = ("https://www.kaggle.com/api/v1/datasets/download/deepsportradar/"
               "basketball-instants-dataset/" + urllib.parse.quote(name, safe=""))
        response = requests.get(url, params={"datasetVersionNumber": 4}, timeout=60)
        response.raise_for_status()
        payload = response.content
        if zipfile.is_zipfile(io.BytesIO(payload)):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = archive.namelist()
                if members != [Path(name).name]:
                    raise ValueError(f"unexpected compressed member: {name} {members}")
                payload = archive.read(members[0])
        if len(payload) != SIZES[name]:
            raise ValueError(f"size mismatch: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return {"name": name, "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def main():
    with zipfile.ZipFile(METADATA) as archive:
        records = json.loads(archive.read("basketball-instants-dataset.json"))
    records = [row for row in records if row["arena_label"] == "KS-FR-CAEN" and row["game_id"] == 24547]
    if len(records) != 10:
        raise ValueError("expected ten supplementary heldout instants")
    names = []
    for row in records:
        ball = next(item for item in row["annotations"] if item["type"] == "ball")
        stem = f"KS-FR-CAEN/24547/camcourt{ball['image'] + 1}_{row['timestamp']}"
        names.extend((stem + ".json", stem + "_0.png"))
    if any(name not in SIZES for name in names):
        raise ValueError("file absent from pinned Kaggle list")
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(fetch, names))
    output = HERE / "DEEPSPORTRADAR_CAEN24547_LOCAL_FILE_HASHES_2026-09-21.json"
    output.write_text(json.dumps({"dataset_version": 4, "game": "KS-FR-CAEN/24547",
                                  "files": result}, indent=2) + "\n", encoding="utf-8")
    print("downloaded", len(result), "files", sum(row["bytes"] for row in result), "bytes", flush=True)


if __name__ == "__main__":
    main()
