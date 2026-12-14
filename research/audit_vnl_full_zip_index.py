"""Check the published VNL frame inventory before full-frame modeling."""

import json
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).parent
ZIP = Path(r"local/data/public_data/VNL-STES/vnl_1.5_official_2026_09_28.zip")
OUT = ROOT / "vnl_full_zip_index_2026-09-28.json"
PREFIX = "vnl_1.5/frames_224p/"


def main():
    rows = [row for split in ("train", "val", "test")
            for row in json.loads((ROOT / f"vnl_public_{split}.json").read_text(encoding="utf-8"))]
    assert len(rows) == 1028 and len({row["video"] for row in rows}) == len(rows)
    by_video = defaultdict(set)
    with zipfile.ZipFile(ZIP) as archive:
        for name in archive.namelist():
            if name.startswith(PREFIX) and name.endswith(".jpg"):
                video, frame = name[len(PREFIX):].rsplit("/", 1)
                by_video[video].add(int(frame[:-4]))
        assert len(by_video) == 1029
        archive.read("vnl_1.5/test.json")  # ZIP CRC on a published label file.
    extras, missing = [], []
    for row in rows:
        video = row["video"]
        expected = set(range(row["num_frames"]))
        missing.extend(f"{video}/{frame:06d}.jpg" for frame in expected - by_video[video])
        extras.extend(f"{video}/{frame:06d}.jpg" for frame in by_video[video] - expected)
    published = {row["video"] for row in rows}
    orphan = {video: len(frames) for video, frames in by_video.items() if video not in published}
    result = {"zip_bytes": ZIP.stat().st_size, "published_videos": len(rows),
              "published_frames": sum(row["num_frames"] for row in rows),
              "zip_jpegs": sum(map(len, by_video.values())),
              "missing_required_frames": sorted(missing), "extra_published_frames": sorted(extras),
              "unlisted_video_frame_counts": orphan}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: (len(value) if isinstance(value, list) else value)
                      for key, value in result.items()}, indent=2))
    assert not missing, "required frame missing; do not score"


if __name__ == "__main__":
    main()
