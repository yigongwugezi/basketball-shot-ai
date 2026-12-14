"""Check public Molmo2 LaTOT derivative against the LaTOT author's split lists."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests


PARQUET = Path(r"local/data/public_data/LaTOT_molmo2_point_tracks.parquet")
OUTPUT = Path(__file__).with_name("latot_molmo2_derived_label_audit_2026-09-23.json")
SOURCE = "https://huggingface.co/datasets/allenai/molmo2-single-object-track"
SPLITS = "https://raw.githubusercontent.com/ZYB0726/MKDNet/main/"


def main():
    rows = pq.read_table(PARQUET).to_pylist()
    assert len(rows) % 2 == 0
    half = len(rows) // 2
    repeated = all(
        rows[i]["video"] == rows[i + half]["video"]
        and rows[i]["frame_trajectories"] == rows[i + half]["frame_trajectories"]
        for i in range(half)
    )
    split_lists = {}
    for split in ("train", "test"):
        response = requests.get(SPLITS + split + ".txt", timeout=20)
        response.raise_for_status()
        split_lists[split] = {line.removesuffix(".txt") for line in response.text.splitlines()}
    videos = {row["video"] for row in rows}
    digest = hashlib.sha256(PARQUET.read_bytes()).hexdigest()
    result = {
        "source": SOURCE, "official_split_lists": SPLITS,
        "parquet_sha256": digest, "rows": len(rows), "unique_video_names": len(videos),
        "second_half_exactly_repeats_first_tracks": repeated,
        "frame_trajectory_rows_including_repeats": sum(len(row["frame_trajectories"]) for row in rows),
        "occluded_point_flags_true": sum(
            point["occluded"] for row in rows for frame in row["frame_trajectories"]
            for point in frame["points"]
        ),
        "official_train_names": len(split_lists["train"]),
        "official_test_names": len(split_lists["test"]),
        "derived_names_in_official_train": len(videos & split_lists["train"]),
        "derived_names_in_official_test": len(videos & split_lists["test"]),
        "derived_names_outside_official_lists": sorted(videos - set.union(*split_lists.values())),
        "scope": "Point-only derivative; media and source box/absence semantics not audited.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
