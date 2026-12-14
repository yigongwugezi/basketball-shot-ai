from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SAMPLE_RATIOS = (0.08, 0.20, 0.32, 0.44, 0.56, 0.68, 0.80, 0.92)
THUMBNAIL = (200, 113)
VIDEOS_PER_SHEET = 4


def read_frame(capture: cv2.VideoCapture, index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        return np.zeros((THUMBNAIL[1], THUMBNAIL[0], 3), dtype=np.uint8)
    return cv2.resize(frame, THUMBNAIL, interpolation=cv2.INTER_AREA)


def video_row(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if frame_count <= 0 or fps <= 0:
        capture.release()
        raise RuntimeError(f"Unreadable video: {path}")
    indices = [min(frame_count - 1, round((frame_count - 1) * ratio)) for ratio in SAMPLE_RATIOS]
    frames = [read_frame(capture, index) for index in indices]
    capture.release()
    strip = np.hstack(frames)
    header = np.full((46, strip.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(header, path.name, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(
        header,
        "frames " + "  ".join(str(index) for index in indices),
        (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 220, 190), 1, cv2.LINE_AA,
    )
    return np.vstack([header, strip]), {
        "file": path.name,
        "path": str(path),
        "frame_count": frame_count,
        "fps": fps,
        "duration_seconds": frame_count / fps,
        "sample_frames": indices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build raw-frame blind review sheets.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    videos = sorted(
        (path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES),
        key=lambda path: path.name.lower(),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for sheet_number, start in enumerate(range(0, len(videos), VIDEOS_PER_SHEET), 1):
        rows = []
        for path in videos[start:start + VIDEOS_PER_SHEET]:
            row, item = video_row(path)
            item["sheet"] = sheet_number
            rows.append(row)
            manifest.append(item)
        if len(rows) < VIDEOS_PER_SHEET:
            rows.extend(np.zeros_like(rows[0]) for _ in range(VIDEOS_PER_SHEET - len(rows)))
        destination = args.output / f"blind_sheet_{sheet_number:03d}.jpg"
        if not cv2.imwrite(str(destination), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise RuntimeError(f"Could not write {destination}")
    (args.output / "manifest.json").write_text(
        json.dumps({"video_count": len(manifest), "sheet_count": math.ceil(len(videos) / VIDEOS_PER_SHEET), "videos": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    assert len(manifest) == len(videos)
    print(json.dumps({"videos": len(manifest), "sheets": math.ceil(len(videos) / VIDEOS_PER_SHEET), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
