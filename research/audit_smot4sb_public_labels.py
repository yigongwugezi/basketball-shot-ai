"""Audit official SMOT4SB annotations without counting cumulative phases twice."""

import collections
import hashlib
import json
import zipfile
from pathlib import Path


DATA = Path(r"local/data/public_data")
OUT = Path(__file__).with_name("smot4sb_public_label_audit_2026-09-23.json")


def read(phase):
    path = DATA / f"SMOT4SB_phase{phase}_annotations.zip"
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        raw = z.read("train.json")
    return json.loads(raw), {"zip_bytes": path.stat().st_size,
                             "zip_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "json_sha256": hashlib.sha256(raw).hexdigest()}


def summarize(d):
    frames = {x["id"]: x for x in d["images"]}
    by_video = collections.defaultdict(list)
    tracks = collections.defaultdict(list)
    for a in d["annotations"]:
        im = frames[a["image_id"]]
        video, frame = im["video_id"], im["frame_id"]
        w, h = a["bbox"][2:4]
        if w > 0 and h > 0:
            by_video[video].append((frame, a["track_id"], w, h))
            tracks[(video, a["track_id"])].append((frame, w, h))
    gaps = collections.defaultdict(list)
    for (video, _), seq in tracks.items():
        for left, right in zip(sorted(seq), sorted(seq)[1:]):
            if right[0] - left[0] > 1:
                gaps[video].append({"length": right[0] - left[0] - 1,
                                    "end_width": right[1], "end_height": right[2]})
    tiny = lambda x: x[2] < 16 and x[3] < 16
    return {
        "videos": len(d["videos"]), "images": len(frames), "annotations": len(d["annotations"]),
        "video_names": {str(v["id"]): v.get("file_name", v.get("name", "")) for v in d["videos"]},
        "tiny16_box_rows": sum(tiny(x) for boxes in by_video.values() for x in boxes),
        "tiny16_videos": sum(any(tiny(x) for x in boxes) for boxes in by_video.values()),
        "tiny16_tracks": sum(any(w < 16 and h < 16 for _, w, h in seq) for seq in tracks.values()),
        "gap_count": sum(map(len, gaps.values())),
        "tiny16_gap_ends": sum(g["end_width"] < 16 and g["end_height"] < 16
                                for xs in gaps.values() for g in xs),
        "tiny16_gap_videos": sum(any(g["end_width"] < 16 and g["end_height"] < 16
                                      for g in xs) for xs in gaps.values()),
        "gap_ge5_tiny16_ends": sum(g["length"] >= 5 and g["end_width"] < 16 and g["end_height"] < 16
                                    for xs in gaps.values() for g in xs),
        "gap_ge5_tiny16_videos": sum(any(g["length"] >= 5 and g["end_width"] < 16 and g["end_height"] < 16
                                         for g in xs) for xs in gaps.values()),
        "per_video": {str(v): {"frames": sum(x["video_id"] == v for x in frames.values()),
                               "boxes": len(by_video[v]), "tiny16": sum(tiny(x) for x in by_video[v]),
                               "gaps": len(gaps[v]),
                               "gap_ge5_tiny16_ends": sum(g["length"] >= 5 and g["end_width"] < 16 and g["end_height"] < 16 for g in gaps[v])}
                      for v in {x["id"] for x in d["videos"]}},
    }


def main():
    p1, m1 = read(1)
    p2, m2 = read(2)
    # The second phase is cumulative only if the original first-phase records are identical.
    cumulative = all(p2[k][:len(p1[k])] == p1[k] for k in ("images", "annotations", "videos"))
    result = {"official_repo": "https://github.com/IIM-TTIJ/MVA2025-SMOT4SB",
              "phase_1": {**m1, **summarize(p1)}, "phase_2": {**m2, **summarize(p2)},
              "phase_2_cumulative_exact_prefix": cumulative}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for k in ("phase_1", "phase_2"):
        print(k, {x: result[k][x] for x in ("videos", "images", "annotations", "tiny16_box_rows", "tiny16_videos", "tiny16_tracks", "gap_count", "tiny16_gap_ends", "tiny16_gap_videos", "gap_ge5_tiny16_ends", "gap_ge5_tiny16_videos")})
    print("cumulative_exact_prefix", cumulative)


if __name__ == "__main__":
    main()
