#!/usr/bin/env python3
"""Validate the canonical on-disk contract before frozen P-EYE inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_benchmark(benchmark: Path, check_hashes: bool = True) -> dict[str, Any]:
    benchmark = benchmark.resolve()
    manifest_path = benchmark / "canonical_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = ("benchmark_id", "frame_count", "fps", "source_video", "source_video_sha256")
    missing = [key for key in required if manifest.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Canonical manifest missing required fields: {', '.join(missing)}")
    frame_count = int(manifest["frame_count"])
    fps = float(manifest["fps"])
    width = int(manifest.get("width_px", manifest.get("width", 0)))
    height = int(manifest.get("height_px", manifest.get("height", 0)))
    if frame_count <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("frame_count, fps, width, and height must be positive")
    source = Path(manifest["source_video"])
    if not source.is_file():
        raise FileNotFoundError(f"Source/case video missing: {source}")
    source_provenance = manifest.get("source_path") or manifest.get("parent_source_video")
    case_provenance = manifest.get("case_video") or manifest.get("source_video")
    if not source_provenance or not case_provenance:
        raise ValueError("Manifest must include source and case provenance")
    frame_paths = sorted((benchmark / "frames").glob("frame_*.jpg"))
    if len(frame_paths) != frame_count:
        raise ValueError(f"Frame inventory mismatch: manifest={frame_count}, files={len(frame_paths)}")
    expected_names = [f"frame_{index:06d}.jpg" for index in range(frame_count)]
    if [path.name for path in frame_paths] != expected_names:
        raise ValueError("Canonical frame names are not a contiguous frame_000000.jpg sequence")
    for frame_path in (frame_paths[0], frame_paths[-1]):
        image = cv2.imread(str(frame_path))
        if image is None or image.shape[1] != width or image.shape[0] != height:
            raise ValueError(f"Canonical frame dimensions do not match manifest: {frame_path}")
    capture = cv2.VideoCapture(str(source))
    try:
        video_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = float(capture.get(cv2.CAP_PROP_FPS))
        video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if video_width != width or video_height != height or video_fps <= 0:
        raise ValueError("Source/case video metadata is incompatible with the canonical manifest")
    if abs(video_fps - fps) > 0.1:
        raise ValueError("Source/case video timing is incompatible with the canonical manifest")
    if abs(video_frames - frame_count) > 1:
        capture = cv2.VideoCapture(str(source))
        decoded_frames = 0
        try:
            while capture.read()[0]:
                decoded_frames += 1
        finally:
            capture.release()
        if decoded_frames != frame_count:
            raise ValueError("Source/case video timing is incompatible with the canonical manifest")
    actual_hash = sha256(source) if check_hashes else None
    if check_hashes and actual_hash != manifest["source_video_sha256"]:
        raise ValueError("Source/case video SHA256 does not match the canonical manifest")
    return {
        "valid": True,
        "benchmark": str(benchmark),
        "benchmark_id": manifest["benchmark_id"],
        "frame_count": frame_count,
        "fps": fps,
        "width_px": width,
        "height_px": height,
        "source_video": str(source),
        "source_video_sha256": actual_hash or manifest["source_video_sha256"],
        "source_provenance": str(source_provenance),
        "case_provenance": str(case_provenance),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a P-EYE canonical benchmark before inference.")
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate_benchmark(args.benchmark, not args.skip_hash_check), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
