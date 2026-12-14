"""Audit the official public TAP-Vid-DAVIS pickle without altering annotations."""

import collections
import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np


ZIP = Path(r"local/data/public_data/TAPVid/tapvid_davis.zip")
OUT = Path(__file__).with_name("tapvid_davis_public_label_audit_2026-09-23.json")


def main():
    h = hashlib.sha256()
    with ZIP.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(block)
    with zipfile.ZipFile(ZIP) as archive, archive.open(
        "tapvid_davis/tapvid_davis.pkl"
    ) as src:
        videos = pickle.load(src)

    rows = []
    for name, item in videos.items():
        frames, points, occluded = item["video"], item["points"], item["occluded"]
        assert frames.ndim == 4 and points.shape == (*occluded.shape, 2)
        assert frames.shape[0] == points.shape[1]
        visible = ~occluded
        first = np.argmax(visible, axis=1)
        has_query = visible.any(axis=1)
        strict_return = visible[:, 1:] & occluded[:, :-1]
        strict_return[np.arange(len(points)), np.maximum(0, first - 1)] = False
        return_counts = strict_return.sum(axis=1)
        visible_points = points[visible]
        rows.append(
            {
                "video": name,
                "frames": int(len(frames)),
                "height": int(frames.shape[1]),
                "width": int(frames.shape[2]),
                "tracks": int(len(points)),
                "tracks_with_visible_query": int(has_query.sum()),
                "tracks_with_strict_return": int((return_counts > 0).sum()),
                "strict_return_events": int(return_counts.sum()),
                "visible_labeled_positions": int(visible.sum()),
                "visible_point_finite": bool(np.isfinite(visible_points).all()),
                "visible_coordinate_min": visible_points.min(axis=0).tolist(),
                "visible_coordinate_max": visible_points.max(axis=0).tolist(),
                "visible_coordinate_outside_unit": int(
                    ((visible_points < 0) | (visible_points > 1)).any(axis=1).sum()
                ),
                "query_frame0_tracks": int(visible[:, 0].sum()),
            }
        )
    result = {
        "source_url": "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip",
        "zip_bytes": ZIP.stat().st_size,
        "zip_sha256": h.hexdigest(),
        "videos": len(rows),
        "total_tracks": sum(x["tracks"] for x in rows),
        "total_tracks_with_strict_return": sum(
            x["tracks_with_strict_return"] for x in rows
        ),
        "total_strict_return_events": sum(x["strict_return_events"] for x in rows),
        "total_visible_positions": sum(x["visible_labeled_positions"] for x in rows),
        "all_visible_points_finite": all(x["visible_point_finite"] for x in rows),
        "total_visible_coordinate_outside_unit": sum(
            x["visible_coordinate_outside_unit"] for x in rows
        ),
        "per_video": rows,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_video"}, indent=2))
    print("return_video_count", sum(x["strict_return_events"] > 0 for x in rows))
    print("return_counts", collections.Counter(x["strict_return_events"] for x in rows))


if __name__ == "__main__":
    main()
