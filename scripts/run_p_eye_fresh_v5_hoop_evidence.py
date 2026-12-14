#!/usr/bin/env python3
"""Cache independent hoop detections for the burned V5 lifecycle ablation."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
from ultralytics import YOLO

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
MODEL = Path(r"local/data/tools/external/ShotFormCorrecter/runs/detect/train/weights/best.pt")
ANCHORS = ROOT / "V4_INTERACTION_ANCHOR" / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"
OUT = ROOT / "V5_HOOP_EVIDENCE.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    anchors = {int(row["case"]): row for row in load(ANCHORS)["cases"] if row.get("anchor")}
    model = YOLO(str(MODEL))
    rows = []
    for case, anchor in sorted(anchors.items()):
        event = int(anchor["evidence"]["event_frame"])
        sample_frames = sorted({max(0, event - 12), event, min(111, event + 24)})
        paths = [ROOT / "CASES" / f"FRESH25_V3_{case:02d}" / "frames" / f"frame_{frame:06d}.jpg" for frame in sample_frames]
        results = model.predict([str(path) for path in paths], conf=0.10, verbose=False, device="cpu")
        detections = []
        for frame, result in zip(sample_frames, results):
            for box, confidence, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                if int(cls) != 1:
                    continue
                detections.append({"frame": frame, "xyxy": [float(v) for v in box], "confidence": float(confidence)})
        if detections:
            # The camera is fixed within a clip.  Coordinate-wise medians reject
            # occasional duplicate/loose boxes without using ball ground truth.
            box = [statistics.median(item["xyxy"][index] for item in detections) for index in range(4)]
            status = "AVAILABLE"
        else:
            box = None
            status = "WITHHELD_NO_HOOP_DETECTION"
        row = {"case": case, "status": status, "hoop_xyxy": box, "samples": detections}
        rows.append(row)
        print(f"CASE {case:02d}: {status} {box}", flush=True)
    OUT.write_text(json.dumps({
        "schema_version": "P_EYE_FRESH_V5_HOOP_EVIDENCE_V1",
        "ground_truth_read": False,
        "model_path": str(MODEL),
        "model_names": model.names,
        "license_provenance": "NOT_DECLARED_IN_LOCAL_UPSTREAM_CHECKOUT_RESEARCH_ONLY",
        "cases": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
