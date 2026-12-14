#!/usr/bin/env python3
"""Export broad D-FINE-L sports-ball proposals for P-EYE fusion."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image

DFINE = Path(r"local/data/model_zoo/P-EYE-01/D-FINE")
BENCHMARK = Path(r"local/data/benchmarks/P-EYE-01/CANONICAL_EYE_TEST_01")
WEIGHTS = DFINE / "weights" / "dfine_l_coco.pth"
CONFIG = DFINE / "configs" / "dfine" / "dfine_hgnetv2_l_coco.yml"
CANDIDATE_FLOOR = 0.01
SPORTS_BALL_CLASS = 32


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    args = parser.parse_args()
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    sys.path.insert(0, str(DFINE))
    from src.core import YAMLConfig

    manifest = json.loads((args.benchmark / "canonical_manifest.json").read_text(encoding="utf-8"))
    config = YAMLConfig(str(CONFIG), resume=str(WEIGHTS))
    config.yaml_cfg["HGNetv2"]["pretrained"] = False
    checkpoint = torch.load(WEIGHTS, map_location="cpu")
    config.model.load_state_dict(checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"])
    model, postprocessor = config.model.deploy().eval(), config.postprocessor.deploy().eval()
    image_transform = transforms.Compose([transforms.Resize((640, 640)), transforms.ToTensor()])
    frame_paths = sorted((args.benchmark / "frames").glob("frame_*.jpg"))
    if len(frame_paths) != manifest["frame_count"]:
        raise RuntimeError("Canonical frame inventory is incomplete")

    rows = []
    started = time.perf_counter()
    with torch.inference_mode():
        for frame_index, frame_path in enumerate(frame_paths):
            image = Image.open(frame_path).convert("RGB")
            width, height = image.size
            labels, boxes, scores = postprocessor(
                model(image_transform(image).unsqueeze(0)), torch.tensor([[width, height]])
            )
            detections = []
            for label, box, score in zip(labels[0], boxes[0], scores[0]):
                if int(label) != SPORTS_BALL_CLASS or float(score) < CANDIDATE_FLOOR:
                    continue
                x1, y1, x2, y2 = [round(float(v), 3) for v in box.tolist()]
                detections.append({
                    "center_x": round((x1 + x2) / 2, 3),
                    "center_y": round((y1 + y2) / 2, 3),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "confidence": round(float(score), 6),
                    "class_id": SPORTS_BALL_CLASS,
                    "class_name": "sports ball",
                    "source_model": "dfine_l",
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
            "id": "dfine_l",
            "weights_path": str(WEIGHTS),
            "weights_sha256": sha256(WEIGHTS),
            "candidate_floor": CANDIDATE_FLOOR,
            "candidate_floor_role": "proposal generation only; not an acceptance threshold",
            "candidate_floor_origin": "versioned generic engineering floor; never optimize it on canonical held-out clips",
            "target_class": {"id": SPORTS_BALL_CLASS, "name": "sports ball"},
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
    destination = args.benchmark / "predictions" / "dfine_l_candidate_pool_v0.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(destination), **payload["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
