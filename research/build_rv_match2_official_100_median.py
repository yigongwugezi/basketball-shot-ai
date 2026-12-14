"""Build RacketVision's optional 100-JPG, full-match median from public match2 videos."""

import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
REVISION = "85157ca21faa2abca96d837dd2b963738029bcc8"
BASE = f"https://huggingface.co/datasets/linfeng302/RacketVision/resolve/{REVISION}/tabletennis/videos/"
NAMES = tuple(f"match2_{i:03d}" for i in range(20))
OUTPUT = ROOT / "match2_full_match_100_jpg_median.npz"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name):
    dest = ROOT / "videos" / f"{name}.mp4"
    if not dest.is_file():
        part = dest.with_suffix(".mp4.partial")
        with urlopen(BASE + f"{name}.mp4", timeout=120) as source, part.open("wb") as out:
            while chunk := source.read(1 << 20):
                out.write(chunk)
        part.replace(dest)
    return dest


def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return count


def main():
    files = [fetch(name) for name in NAMES]
    counts = [count_frames(path) for path in files]
    assert min(counts) > 0
    total = sum(counts)
    selected = np.linspace(0, total - 1, 100, dtype=int)
    manifest = {"revision": REVISION, "sampling": "official create_median.py --max_frames 100 across all match2 JPG frame paths",
                "total_frames": total, "sample_indices": selected.tolist(), "videos": []}
    with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".median.dat", delete=False) as tmp:
        scratch = Path(tmp.name)
    stack = np.memmap(scratch, dtype=np.uint8, mode="w+", shape=(100, 1080, 1920, 3))
    try:
        offset = 0
        filled = 0
        for name, path, count in zip(NAMES, files, counts):
            wanted = set(int(i - offset) for i in selected if offset <= i < offset + count)
            cap = cv2.VideoCapture(str(path))
            assert cap.isOpened(), path
            for i in range(count):
                ok, frame = cap.read()
                assert ok, (name, i)
                if i in wanted:
                    assert frame.shape == (1080, 1920, 3), (name, frame.shape)
                    ok, jpg = cv2.imencode(".jpg", frame)
                    assert ok
                    decoded = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                    stack[filled] = decoded
                    filled += 1
            cap.release()
            manifest["videos"].append({"name": name, "url": BASE + f"{name}.mp4", "frames": count,
                                       "bytes": path.stat().st_size, "sha256": sha256(path)})
            offset += count
            print(name, count, len(wanted), flush=True)
        assert filled == 100 and offset == total
        stack.partition((49, 50), axis=0)
        median = ((stack[49].astype(np.uint16) + stack[50]) // 2).astype(np.uint8)
        np.savez(OUTPUT, median=median)
        manifest["median"] = {"path": str(OUTPUT), "sha256": sha256(OUTPUT), "shape": list(median.shape)}
        report = ROOT / "match2_full_match_100_jpg_median_manifest.json"
        report.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(report, flush=True)
    finally:
        del stack
        scratch.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
