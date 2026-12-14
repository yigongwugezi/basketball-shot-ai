#!/usr/bin/env python3
"""Export broad RF-DETR sports-ball proposals for P-EYE fusion."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

BENCHMARK = Path(r"local/data/benchmarks/P-EYE-01/CANONICAL_EYE_TEST_01")
MODEL_CACHE = Path(r"local/data/model_zoo/P-EYE-01/RF-DETR")
CANDIDATE_FLOOR = 0.01
SPORTS_BALL_COCO_CLASS = 37
WEIGHT_FILENAMES = {"medium": "rf-detr-medium.pth", "large": "rf-detr-large-2026.pth"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(variant: str):
    os.environ["RF_HOME"] = str(MODEL_CACHE)
    from rfdetr import RFDETRLarge, RFDETRMedium

    weights = MODEL_CACHE / WEIGHT_FILENAMES[variant]
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return (RFDETRMedium if variant == "medium" else RFDETRLarge)(
        pretrain_weights=str(weights), trust_checkpoint=True
    )


def run_candidate_pools(
    benchmark: Path,
    variants: list[str],
    output_dir: Path | None = None,
) -> list[Path]:
    os.environ["RF_HOME"] = str(MODEL_CACHE)
    benchmark = benchmark.resolve()
    manifest = json.loads((benchmark / "canonical_manifest.json").read_text(encoding="utf-8"))
    frame_paths = sorted((benchmark / "frames").glob("frame_*.jpg"))
    if len(frame_paths) != manifest["frame_count"]:
        raise RuntimeError("Canonical frame inventory is incomplete")
    output_dir = (output_dir or (benchmark / "predictions")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = []
    for variant in variants:
        weights = MODEL_CACHE / WEIGHT_FILENAMES[variant]
        model = load_model(variant)
        weights_sha256 = sha256(weights)
        rows = []
        started = time.perf_counter()
        for frame_index, frame_path in enumerate(frame_paths):
            prediction = model.predict(str(frame_path), threshold=CANDIDATE_FLOOR)
            detections = []
            for xyxy, confidence, class_id in zip(prediction.xyxy, prediction.confidence, prediction.class_id):
                if int(class_id) != SPORTS_BALL_COCO_CLASS:
                    continue
                x1, y1, x2, y2 = [round(float(v), 3) for v in xyxy]
                detections.append({
                    "center_x": round((x1 + x2) / 2, 3), "center_y": round((y1 + y2) / 2, 3),
                    "bbox_xyxy": [x1, y1, x2, y2], "confidence": round(float(confidence), 6),
                    "class_id": SPORTS_BALL_COCO_CLASS, "class_name": "sports ball",
                    "source_model": f"rf_detr_{variant}", "evidence_type": "OBSERVED",
                })
            rows.append({
                "frame_index": frame_index, "timestamp": round(frame_index / manifest["fps"], 6),
                "status": "MISSING" if not detections else "DETECTED" if len(detections) == 1 else "MULTIPLE",
                "detections": detections,
            })
        elapsed = time.perf_counter() - started
        payload = {
            "contract_version": "P-EYE-DETECTOR-OBSERVATION-V1", "benchmark_id": manifest["benchmark_id"],
            "source_video_sha256": manifest["source_video_sha256"],
            "model": {"id": f"rf_detr_{variant}", "weights_path": str(weights), "weights_sha256": weights_sha256,
                      "candidate_floor": CANDIDATE_FLOOR, "candidate_floor_role": "proposal generation only; not an acceptance threshold",
                      "candidate_floor_origin": "versioned generic engineering floor; never optimize it on canonical held-out clips",
                      "target_class": {"id": SPORTS_BALL_COCO_CLASS, "name": "sports ball"}},
            "summary": {"frames": len(rows), "detected_frames": sum(bool(row["detections"]) for row in rows),
                        "missing_frames": sum(not row["detections"] for row in rows),
                        "multiple_frames": sum(len(row["detections"]) > 1 for row in rows),
                        "candidate_count": sum(len(row["detections"]) for row in rows), "elapsed_s": round(elapsed, 4),
                        "latency_ms_per_frame": round(1000 * elapsed / len(rows), 3)},
            "frames": rows,
        }
        destination = output_dir / f"rf_detr_{variant}_candidate_pool_v0.json"
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        destinations.append(destination)
        print(json.dumps({"path": str(destination), **payload["summary"]}, ensure_ascii=False))
        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return destinations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--variant", choices=("medium", "large"), action="append")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    variants = args.variant or ["medium"]
    run_candidate_pools(args.benchmark, variants, args.output_dir)


if __name__ == "__main__":
    main()
