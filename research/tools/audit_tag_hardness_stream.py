"""Measure TAG validation target size and visibility without retaining the archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from extract_tag_selection_stream import RangeReader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk-mib", type=int, default=32)
    args = parser.parse_args()

    metadata_bytes = args.metadata.read_bytes()
    metadata = json.loads(metadata_bytes)
    expected_videos = set(metadata["videos"])
    expected_frames = sum(v["frame_range"]["frame_nums"] for v in metadata["videos"].values())
    areas: dict[str, list[float]] = defaultdict(list)
    visibility: dict[str, dict] = {}
    point_files = mask_files = 0

    reader = RangeReader(args.url, args.chunk_mib * 2**20, retries=20, timeout=300)
    with tarfile.open(fileobj=reader, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            source = archive.extractfile(member)
            if source is None:
                continue
            if "Points" in parts and member.name.lower().endswith(".npz"):
                video_id = Path(member.name).stem
                if video_id in expected_videos:
                    data = np.load(io.BytesIO(source.read()))
                    visible = data["visibs"].astype(bool)
                    visibility[video_id] = {
                        "point_slots": int(visible.size),
                        "visible_slots": int(visible.sum()),
                        "trajectory0_visible_fraction": float(visible[:, 0].mean()),
                    }
                    point_files += 1
            elif "Annotations" in parts and member.name.lower().endswith(".png"):
                index = parts.index("Annotations")
                if len(parts) > index + 2 and parts[index + 1] in expected_videos:
                    video_id = parts[index + 1]
                    mask = np.asarray(Image.open(io.BytesIO(source.read())))
                    areas[video_id].append(float((mask > 0).mean()))
                    mask_files += 1
                    if mask_files % 5000 == 0:
                        print(f"masks {mask_files}/{expected_frames}", flush=True)
            if point_files == len(expected_videos) and mask_files == expected_frames:
                break

    if point_files != len(expected_videos) or mask_files != expected_frames:
        raise RuntimeError(f"incomplete audit: points={point_files}, masks={mask_files}")
    videos = {}
    for video_id, meta in metadata["videos"].items():
        values = np.asarray(areas[video_id])
        videos[video_id] = {
            "source": meta["source"],
            "class": meta["class"],
            "frames": int(len(values)),
            "median_area_fraction": float(np.median(values)),
            "p10_area_fraction": float(np.quantile(values, 0.1)),
            "minimum_area_fraction": float(values.min()),
            "empty_mask_fraction": float((values == 0).mean()),
            **visibility[video_id],
        }
    result = {
        "dataset": "MCG-NJU/Tracking-Any-Granularity valid",
        "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "point_files": point_files,
        "mask_files": mask_files,
        "videos": videos,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
