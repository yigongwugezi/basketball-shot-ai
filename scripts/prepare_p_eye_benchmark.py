#!/usr/bin/env python3
"""Create a complete canonical frame inventory from one video, fail-fast."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a complete P-EYE canonical benchmark.")
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--source-unit", default=None)
    parser.add_argument("--source-sha256", default=None)
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    source = args.source_video.resolve()
    manifest_path = benchmark / "canonical_manifest.json"
    if manifest_path.exists() or any((benchmark / "frames").glob("frame_*.jpg")):
        raise FileExistsError("Refusing to mix a new extraction with an existing canonical benchmark")
    if not source.is_file():
        raise FileNotFoundError(source)
    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Could not read usable source-video metadata")
    frames_dir = benchmark / "frames"
    frames_dir.mkdir(parents=True, exist_ok=False)
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                raise RuntimeError("Source-video frame dimensions changed during extraction")
            destination = frames_dir / f"frame_{count:06d}.jpg"
            if not cv2.imwrite(str(destination), frame):
                raise RuntimeError(f"Could not write {destination}")
            count += 1
    finally:
        capture.release()
    if count <= 0:
        raise RuntimeError("Source video contained no decodable frames")
    source_hash = args.source_sha256 or sha256(source)
    if len(source_hash) != 64 or any(character not in "0123456789abcdefABCDEF" for character in source_hash):
        raise ValueError("--source-sha256 must be a 64-character hexadecimal SHA256 digest")
    source_hash = source_hash.lower()
    manifest = {
        "benchmark_id": args.benchmark_id,
        "source_unit": args.source_unit or args.benchmark_id,
        "purpose": "P_EYE_REUSABLE_SOURCE_DETECTOR_CACHE",
        "source_path": str(source),
        "case_video": str(source),
        "source_video": str(source),
        "source_video_sha256": source_hash,
        "case_video_sha256": source_hash,
        "frame_count": count,
        "fps": fps,
        "width_px": width,
        "height_px": height,
        "duration_s": count / fps,
        "provenance": {"extraction": "FULL_SOURCE_VIDEO", "created_by": "prepare_p_eye_benchmark.py"},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(manifest_path), "frame_count": count, "fps": fps}, ensure_ascii=False))


if __name__ == "__main__":
    main()
