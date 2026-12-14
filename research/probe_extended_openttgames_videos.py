"""Read public OpenTTGames MP4 metadata without downloading whole videos."""

import concurrent.futures
import json
import urllib.request
from pathlib import Path

import cv2


BASE = "https://lab.osai.ai/datasets/openttgames/data"


def probe(name):
    url = f"{BASE}/{name}.mp4"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=25) as response:
        length = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag")
        ranges = response.headers.get("Accept-Ranges")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 25000])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video metadata: {url}")
    result = {"url": url, "bytes": length, "etag": etag, "accept_ranges": ranges,
              "fps": cap.get(cv2.CAP_PROP_FPS), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
              "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
              "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return name, result


def main():
    names = [f"game_{i}" for i in range(1, 6)] + [f"test_{i}" for i in range(1, 8)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(probe, names))
    output = Path(__file__).with_name("EXTENDED_OPENTTGAMES_VIDEO_METADATA_2026-09-21.json")
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("videos", len(rows), "fps", sorted({x["fps"] for x in rows.values()}),
          "total_gb", round(sum(x["bytes"] for x in rows.values()) / 1e9, 2))


if __name__ == "__main__":
    main()
