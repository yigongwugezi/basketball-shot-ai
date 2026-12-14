"""Verify the seven local test videos against published HTTP lengths."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    rows = {}
    for index in range(1, 8):
        name = f"test_{index}"
        video = Path(args.video_dir) / f"{name}.mp4"
        size = video.stat().st_size
        if size != metadata[name]["bytes"]:
            raise ValueError(f"wrong size for {name}: {size}")
        digest = hashlib.sha256()
        with video.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        rows[name] = {"path": str(video.resolve()), "bytes": size,
                      "sha256": digest.hexdigest(), "etag": metadata[name]["etag"],
                      "frames": metadata[name]["frames"], "fps": metadata[name]["fps"]}
    Path(args.output).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("verified", len(rows), "videos", sum(row["bytes"] for row in rows.values()), "bytes")


if __name__ == "__main__":
    main()
