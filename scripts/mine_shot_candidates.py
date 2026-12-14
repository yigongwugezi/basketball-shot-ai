from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import cv2
import numpy as np
if TYPE_CHECKING:
    from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.clean25 import clamp_clip, pose_signal, sha256_file, temporal_nms


SEQUENTIAL = "sequential_zero_based"
LEGACY = "opencv_seek"

DEFAULT_CONFIG = {
    "algorithm_version": "CLEAN25_SHOT_MINER_V0.2",
    "frame_access": SEQUENTIAL,
    "pose_backend": "ultralytics_yolo11n_pose_cpu",
    "sampling_fps": 4.0,
    "thresholds": {"pose_confidence": 0.25, "proposal_score": 0.50},
    "temporal_rules": "score local events from raised wrist, head proximity, upward wrist speed, elbow extension",
    "nms_rule": "greedy score-descending temporal NMS, deterministic time tie-break",
    "refractory_interval_seconds": 2.2,
    "candidate_scoring": "0.38*wrist_above_shoulder + 0.22*wrist_near_head + 0.25*upward_speed + 0.15*elbow_extension",
    "primary_player_rule": "largest detected person by bounding-box area per sampled frame",
    "clip_pre_seconds": 1.4,
    "clip_post_seconds": 2.3,
    "boundary_clamp_rule": "inclusive frame range clamped to [0, parent_frame_count-1]",
}


@contextmanager
def video_capture(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {path}")
        yield capture
    finally:
        capture.release()


def sample_frames(capture, frame_count, step, clock):
    if clock not in (LEGACY, SEQUENTIAL):
        raise ValueError(f"Unknown frame access: {clock}")
    if clock == LEGACY:
        for n in range(0, frame_count, step):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, n):
                raise OSError(f"Could not seek to sample {n}")
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Could not decode sample {n}")
            yield n, frame
    else:
        for n in range(frame_count):
            if not capture.grab():
                raise OSError(f"Unexpected end of video at frame {n}")
            if n % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    raise OSError(f"Could not decode sample {n}")
                yield n, frame


def extract_pose(result: object) -> tuple[np.ndarray, np.ndarray] | None:
    if result.boxes is None or result.keypoints is None or not len(result.boxes):
        return None
    boxes = np.asarray(result.boxes.xyxy.cpu(), dtype=float)
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    index = int(np.argmax(areas))
    points = np.asarray(result.keypoints.xy[index].cpu(), dtype=float)
    confidence = np.asarray(result.keypoints.conf[index].cpu(), dtype=float) if result.keypoints.conf is not None else np.ones(len(points))
    return points, confidence


def mine(source: dict, config: dict, model: YOLO) -> tuple[list[dict], dict]:
    path = Path(source["absolute_path"])
    fps, frame_count = source["fps"], source["frame_count"]
    step = max(1, round(fps / config["sampling_fps"]))
    clock = config.get("frame_access", LEGACY)
    rows, previous_y, previous_time = [], None, None
    started = time.perf_counter()
    with video_capture(path) as capture:
        for frame_index, frame in sample_frames(capture, frame_count, step, clock):
            result = model.predict(frame, imgsz=640, conf=config["thresholds"]["pose_confidence"], verbose=False, device="cpu")[0]
            pose = extract_pose(result)
            now = frame_index / fps
            if pose is None:
                score, signals = 0.0, {"pose_complete": 0.0}
            else:
                score, signals, previous_y = pose_signal(pose[0], pose[1], previous_y, now - previous_time if previous_time is not None else 1 / config["sampling_fps"])
            rows.append({"frame_index": frame_index, "time_seconds": now, "score": score, "signals": signals})
            previous_time = now
    peaks = temporal_nms(rows, config["thresholds"]["proposal_score"], config["refractory_interval_seconds"])
    candidates = []
    for number, peak in enumerate(peaks, 1):
        start, end = clamp_clip(peak["frame_index"], frame_count, fps, config["clip_pre_seconds"], config["clip_post_seconds"])
        candidates.append({
            "candidate_id": f'{source["source_id"]}_C{number:03d}',
            "parent_source_id": source["source_id"],
            "parent_path": source["absolute_path"],
            "parent_sha256": source["sha256"],
            "proposal_peak_frame": peak["frame_index"],
            "proposal_peak_time": round(peak["time_seconds"], 6),
            "clip_start_frame": start,
            "clip_start_time": round(start / fps, 6),
            "clip_end_frame": end,
            "clip_end_time": round(end / fps, 6),
            "proposal_score": peak["score"],
            "proposal_signals": peak["signals"],
            "proposal_reason": "release-like pose temporal peak",
        })
        if clock == SEQUENTIAL:
            candidates[-1]["frame_access"] = clock
    return candidates, {"sampled_frames": len(rows), "runtime_seconds": round(time.perf_counter() - started, 3), "proposal_count": len(candidates)}


def encode_windows(capture, items, start, folder, source):
    starts = {}
    for item in items:
        starts.setdefault(item["clip_start_frame"], []).append(item)
    writers = {}
    size = (source["width_px"], source["height_px"])
    try:
        for n in range(start, max(row["clip_end_frame"] for row in items) + 1):
            if not capture.grab():
                raise OSError(f"Unexpected end of video at frame {n}")
            for item in starts.get(n, ()):
                name = item["candidate_id"]
                path = folder / f"{name}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), source["fps"], size)
                writers[name] = writer, item["clip_end_frame"]
                if not writer.isOpened():
                    raise OSError(f"Could not open video writer: {path}")
            if writers:
                ok, frame = capture.retrieve()
                if not ok or frame.shape[1::-1] != size:
                    raise OSError(f"Invalid decoded image at frame {n}; expected {size}")
                for name, (writer, end) in list(writers.items()):
                    writer.write(frame)
                    if n == end:
                        writer.release()
                        del writers[name]
    finally:
        for writer, _ in writers.values():
            writer.release()


def write_clips(source: dict, candidates: list[dict], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if not candidates:
        return
    clocks = {row.get("frame_access", LEGACY) for row in candidates}
    if clocks not in ({LEGACY}, {SEQUENTIAL}):
        raise ValueError(f"Incompatible candidate frame access: {clocks}")
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate IDs")
    for c in candidates:
        if not (0 <= c["clip_start_frame"] <= c["clip_end_frame"]):
            raise ValueError(f"Invalid interval for {c['candidate_id']}")
    with TemporaryDirectory(dir=destination) as tmp:
        folder = Path(tmp)
        with video_capture(source["absolute_path"]) as capture:
            if clocks == {SEQUENTIAL}:
                encode_windows(capture, candidates, 0, folder, source)
            else:
                for c in candidates:
                    start = c["clip_start_frame"]
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
                        raise OSError(f"Could not seek to frame {start}")
                    encode_windows(capture, [c], start, folder, source)
        for c in candidates:
            path = folder / f'{c["candidate_id"]}.mp4'
            with video_capture(path) as clip:
                decoded = 0
                while clip.grab():
                    decoded += 1
            if decoded != c["clip_end_frame"] - c["clip_start_frame"] + 1:
                raise OSError(f"Encoded clip length mismatch: {path.name}, {decoded} frames")
        for c in candidates:
            target = destination / f'{c["candidate_id"]}.mp4'
            (folder / target.name).replace(target)
        for c in candidates:
            c["clip_path"] = str(destination / f'{c["candidate_id"]}.mp4')


def frozen_config(output: Path) -> dict:
    config = dict(DEFAULT_CONFIG)
    files = [ROOT / "backend" / "clean25.py", Path(__file__).resolve()]
    config["code_version"] = {str(path.relative_to(ROOT)): sha256_file(path) for path in files}
    config["selection_status"] = "FROZEN_ON_BURNED_SOURCES_BEFORE_CLEAN25_FRESH_MINING"
    output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config


def main() -> None:
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0"))
    parser.add_argument("--phase", choices=("burned", "fresh"), required=True)
    args = parser.parse_args()
    intake = json.loads((args.output / "SOURCE_INTAKE.json").read_text(encoding="utf-8"))
    frozen_path = args.output / "FROZEN_SHOT_MINER_CONFIG.json"
    if args.phase == "burned":
        config = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else DEFAULT_CONFIG
        sources = [row for row in intake["sources"] if not row["fresh_candidate"]]
    else:
        if not frozen_path.exists():
            raise SystemExit("Frozen config is required before fresh mining")
        config = json.loads(frozen_path.read_text(encoding="utf-8"))
        sources = [row for row in intake["sources"] if row["fresh_candidate"]]
    model = YOLO(str(ROOT / "yolo11n-pose.pt"))
    summaries = []
    for source in sources:
        candidates, summary = mine(source, config, model)
        destination = args.output / ("BURNED_DEVELOPMENT" if args.phase == "burned" else "MINING") / source["source_id"]
        write_clips(source, candidates, destination / "clips")
        payload = {"algorithm_version": config["algorithm_version"], "source": source, "summary": summary, "candidates": candidates}
        (destination / "candidates.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summaries.append({"source_id": source["source_id"], **summary})
        print(json.dumps(summaries[-1]))
    if args.phase == "burned":
        (args.output / "BURNED_DEVELOPMENT_SUMMARY.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        if not frozen_path.exists():
            frozen_config(frozen_path)


if __name__ == "__main__":
    main()
