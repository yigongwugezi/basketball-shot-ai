"""Audit public RefRT test labels by underlying video, not repeated referring queries."""

import collections
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from inspect_m3ot_remote_zip import RangeFile


URL = "https://huggingface.co/datasets/jz-fan/RefRT/resolve/main/test.zip"
SIZE = 5556492021
OUT = Path(__file__).with_name("refrt_public_test_label_audit_2026-09-23.json")


def main():
    videos = collections.defaultdict(list)
    with zipfile.ZipFile(RangeFile(URL, SIZE, block_size=256 << 10)) as z:
        for name in z.namelist():
            if not name.endswith("/gt.txt"):
                continue
            root = name[:-6]
            path = z.read(root + "path.txt").decode().splitlines()[0]
            video = path.rsplit("/", 2)[0]
            body = z.read(name)
            boxes = []
            tracks = collections.defaultdict(list)
            for line in body.decode().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) < 6:
                    continue
                frame, tid = int(parts[0]), int(parts[1])
                w, h = float(parts[4]), float(parts[5])
                if w > 0 and h > 0:
                    boxes.append((frame, tid, w, h))
                    tracks[tid].append((frame, w, h))
            gaps = [(b[0] - a[0] - 1, b[1], b[2])
                    for seq in tracks.values() for a, b in zip(sorted(seq), sorted(seq)[1:])
                    if b[0] - a[0] > 1]
            videos[video].append({"member": name, "sha256_gt": hashlib.sha256(body).hexdigest(),
                                  "box_rows": len(boxes), "tiny16": sum(w < 16 and h < 16 for _, _, w, h in boxes),
                                  "small32": sum(w < 32 and h < 32 for _, _, w, h in boxes),
                                  "tracks": len(tracks), "gaps": len(gaps),
                                  "tiny_gap_ends": sum(w < 16 and h < 16 for _, w, h in gaps)})
    out = {"archive_url": URL, "archive_size": SIZE, "unique_source_videos": len(videos),
           "referring_queries": sum(map(len, videos.values())), "videos": videos}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"unique_source_videos": out["unique_source_videos"],
                      "referring_queries": out["referring_queries"],
                      "videos_with_tiny16": sum(any(q["tiny16"] for q in qs) for qs in videos.values()),
                      "videos_with_tiny_return": sum(any(q["tiny_gap_ends"] for q in qs) for qs in videos.values()),
                      "query_box_rows": sum(q["box_rows"] for qs in videos.values() for q in qs),
                      "query_tiny16": sum(q["tiny16"] for qs in videos.values() for q in qs)}, indent=2))


if __name__ == "__main__":
    main()
