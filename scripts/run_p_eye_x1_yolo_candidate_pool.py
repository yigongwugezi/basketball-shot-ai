#!/usr/bin/env python3
"""Export a deliberately broad YOLO basketball candidate pool for fusion.

Frozen detector-only baselines remain unchanged. This file produces a separate
candidate-pool artifact whose low threshold is a proposal-generation floor, not
an acceptance threshold and not a user-facing confidence gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = Path(r"local/data/benchmarks/P-EYE-01/CANONICAL_EYE_TEST_01")
CANDIDATE_FLOOR = 0.01
MAX_DET = 100

MODELS = {
    "current_general_ball": {
        "path": ROOT / "yolo11n.pt",
        "classes": [0, 32],
        "output_classes": [32],
        "source_model": "YOLO11n COCO sports ball",
    },
    "release_ball_v2": {
        "path": ROOT / "models/release_ball_v2/best.pt",
        "classes": [0],
        "output_classes": [0],
        "source_model": "release_ball_v2",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=tuple(MODELS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.benchmark / "canonical_manifest.json").read_text(encoding="utf-8"))
    frame_paths = sorted((args.benchmark / "frames").glob("frame_*.jpg"))
    if len(frame_paths) != manifest["frame_count"]:
        raise RuntimeError("Canonical frame inventory is incomplete")
    frames = [cv2.imread(str(path)) for path in frame_paths]
    if any(frame is None for frame in frames):
        raise RuntimeError("One or more canonical frames could not be decoded")

    output_dir = args.output_dir or (args.benchmark / "predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        spec = MODELS[model_id]
        model_path = Path(spec["path"])
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model = YOLO(str(model_path))
        rows = []
        started = time.perf_counter()
        for frame_index, frame in enumerate(frames):
            result = model.predict(
                frame,
                imgsz=640,
                conf=CANDIDATE_FLOOR,
                classes=spec["classes"],
                max_det=MAX_DET,
                device=args.device,
                verbose=False,
            )[0]
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    if class_id not in spec["output_classes"]:
                        continue
                    x1, y1, x2, y2 = [round(float(v), 3) for v in box.xyxy[0].tolist()]
                    detections.append({
                        "center_x": round((x1 + x2) / 2, 3),
                        "center_y": round((y1 + y2) / 2, 3),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "confidence": round(float(box.conf[0].item()), 6),
                        "class_id": class_id,
                        "class_name": str(model.names[class_id]),
                        "source_model": model_id,
                        "evidence_type": "OBSERVED",
                    })
            rows.append({
                "frame_index": frame_index,
                "timestamp": round(frame_index / manifest["fps"], 6),
                "status": "MISSING" if not detections else "DETECTED" if len(detections) == 1 else "MULTIPLE",
                "detections": detections,
            })
        elapsed = time.perf_counter() - started
        payload = {
            "contract_version": "P-EYE-DETECTOR-OBSERVATION-V1",
            "benchmark_id": manifest["benchmark_id"],
            "source_video_sha256": manifest["source_video_sha256"],
            "model": {
                "id": model_id,
                "source_model": spec["source_model"],
                "weights_path": str(model_path.resolve()),
                "weights_sha256": sha256(model_path),
                "inference_variant": "640 full-frame broad candidate-pool export",
                "candidate_floor": CANDIDATE_FLOOR,
                "candidate_floor_role": "proposal generation only; not an acceptance threshold",
                "candidate_floor_origin": "versioned generic engineering floor; never optimize it on canonical held-out clips",
                "max_det": MAX_DET,
                "device": args.device,
            },
            "summary": {
                "frames": len(rows),
                "detected_frames": sum(bool(row["detections"]) for row in rows),
                "missing_frames": sum(not row["detections"] for row in rows),
                "multiple_frames": sum(len(row["detections"]) > 1 for row in rows),
                "candidate_count": sum(len(row["detections"]) for row in rows),
                "elapsed_s": round(elapsed, 4),
                "latency_ms_per_frame": round(1000 * elapsed / len(rows), 3),
            },
            "frames": rows,
        }
        destination = output_dir / f"{model_id}_candidate_pool_v0.json"
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"path": str(destination), **payload["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
