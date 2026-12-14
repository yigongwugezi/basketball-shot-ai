from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main_videos(raw_root: Path) -> list[Path]:
    """Choose one primary video per first-level folder, then order by full path."""
    selected = []
    for folder in sorted((path for path in raw_root.iterdir() if path.is_dir()), key=lambda p: str(p).casefold()):
        videos = [path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS]
        if videos:
            selected.append(sorted(videos, key=lambda p: (-p.stat().st_size, str(p).casefold()))[0])
    return sorted(selected, key=lambda p: str(p).casefold())


def videos_in_source_folder(main_video: Path) -> list[Path]:
    return sorted(
        (path for path in main_video.parent.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda path: str(path).casefold(),
    )


def video_metadata(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if min(fps, frame_count, width, height) <= 0:
        raise ValueError(f"Incomplete video metadata: {path}")
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width_px": width,
        "height_px": height,
        "duration_seconds": frame_count / fps,
    }


def historical_hash_index(benchmark_root: Path, excluded: Path | None = None) -> dict[str, list[str]]:
    """Index declared provenance plus retained benchmark source videos."""
    index: dict[str, set[str]] = {}
    candidates = []
    for path in benchmark_root.rglob("*"):
        if excluded and excluded in path.parents:
            continue
        lower = path.name.lower()
        if path.is_file() and path.suffix.lower() == ".json" and any(token in lower for token in ("manifest", "provenance", "summary", "run_state")):
            candidates.append(path)
        elif path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and lower.startswith("source"):
            value = sha256_file(path)
            index.setdefault(value, set()).add(str(path))
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        for value in _strings(data):
            normalized = value.lower()
            if len(normalized) == 64 and all(char in "0123456789abcdef" for char in normalized):
                index.setdefault(normalized, set()).add(str(path))
    return {key: sorted(values, key=str.casefold) for key, values in sorted(index.items())}


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def temporal_nms(rows: list[dict[str, Any]], min_score: float, refractory_seconds: float) -> list[dict[str, Any]]:
    eligible = [row for row in rows if row["score"] >= min_score]
    chosen: list[dict[str, Any]] = []
    for row in sorted(eligible, key=lambda item: (-item["score"], item["time_seconds"])):
        if all(abs(row["time_seconds"] - other["time_seconds"]) >= refractory_seconds for other in chosen):
            chosen.append(row)
    return sorted(chosen, key=lambda item: item["time_seconds"])


def clamp_clip(peak_frame: int, frame_count: int, fps: float, pre_seconds: float, post_seconds: float) -> tuple[int, int]:
    start = max(0, peak_frame - round(pre_seconds * fps))
    end = min(frame_count - 1, peak_frame + round(post_seconds * fps))
    return start, end


def select_up_to_per_source(candidates: list[dict[str, Any]], maximum: int = 4) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    selected = []
    for candidate in candidates:
        source = candidate["parent_source_id"]
        if counts.get(source, 0) < maximum:
            selected.append(candidate)
            counts[source] = counts.get(source, 0) + 1
    return selected


def pose_signal(keypoints: np.ndarray, confidence: np.ndarray, previous_wrist_y: float | None, dt: float) -> tuple[float, dict[str, float], float | None]:
    required = [0, 5, 6, 7, 8, 9, 10, 11, 12]
    if len(keypoints) < 17 or any(confidence[index] < 0.25 for index in required):
        return 0.0, {"pose_complete": 0.0}, previous_wrist_y
    shoulder_y = float(np.mean(keypoints[[5, 6], 1]))
    hip_y = float(np.mean(keypoints[[11, 12], 1]))
    scale = max(hip_y - shoulder_y, 1.0)
    wrist_y = float(np.min(keypoints[[9, 10], 1]))
    wrist_above_shoulder = max(0.0, min(1.0, (shoulder_y - wrist_y) / scale + 0.2))
    wrist_near_head = max(0.0, min(1.0, (keypoints[0, 1] - wrist_y) / scale + 0.25))
    upward_speed = 0.0 if previous_wrist_y is None else max(0.0, min(1.0, (previous_wrist_y - wrist_y) / scale / max(dt, 1e-6) / 1.2))
    extensions = [_joint_extension(keypoints[s], keypoints[e], keypoints[w]) for s, e, w in ((5, 7, 9), (6, 8, 10))]
    elbow_extension = max(extensions)
    score = 0.38 * wrist_above_shoulder + 0.22 * wrist_near_head + 0.25 * upward_speed + 0.15 * elbow_extension
    signals = {
        "pose_complete": 1.0,
        "wrist_above_shoulder": round(wrist_above_shoulder, 4),
        "wrist_near_head": round(wrist_near_head, 4),
        "upward_speed": round(upward_speed, 4),
        "elbow_extension": round(elbow_extension, 4),
    }
    return round(score, 6), signals, wrist_y


def _joint_extension(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float:
    first, second = shoulder - elbow, wrist - elbow
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-6:
        return 0.0
    angle = math.degrees(math.acos(float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))))
    return max(0.0, min(1.0, (angle - 80.0) / 80.0))
