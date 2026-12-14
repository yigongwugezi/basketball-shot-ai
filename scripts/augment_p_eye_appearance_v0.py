#!/usr/bin/env python3
"""Attach a simple, explicit HSV appearance descriptor to boxed P-EYE candidates.

This is a V0 identity cue, not a learned re-identification embedding. Point-only
sports-ball observations are left unchanged because inventing crop geometry would
violate provenance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DESCRIPTOR_KIND = "HSV_H12_S4_V4_V0"


def _normalized_hist(values: np.ndarray, bins: int, upper: float) -> list[float]:
    hist = cv2.calcHist([values], [0], None, [bins], [0.0, upper]).ravel().astype(np.float64)
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return [round(float(value), 8) for value in hist]


def appearance_descriptor(frame: np.ndarray, bbox_xyxy: list[float] | tuple[float, ...], padding: float = 0.10) -> list[float] | None:
    if frame is None or len(bbox_xyxy) != 4:
        return None
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    if x2 <= x1 or y2 <= y1:
        return None
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    left = max(0, int(np.floor(x1 - pad_x)))
    top = max(0, int(np.floor(y1 - pad_y)))
    right = min(width, int(np.ceil(x2 + pad_x)))
    bottom = min(height, int(np.ceil(y2 + pad_y)))
    if right <= left or bottom <= top:
        return None
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    descriptor = []
    descriptor.extend(_normalized_hist(hsv[..., 0], bins=12, upper=180.0))
    descriptor.extend(_normalized_hist(hsv[..., 1], bins=4, upper=256.0))
    descriptor.extend(_normalized_hist(hsv[..., 2], bins=4, upper=256.0))
    return descriptor


def augment_payload(
    payload: dict,
    frame_paths: list[Path],
    frame_cache: dict[int, np.ndarray | None] | None = None,
) -> dict:
    output = json.loads(json.dumps(payload))
    cache = frame_cache if frame_cache is not None else {}
    for frame in output.get("frames", []):
        frame_index = int(frame.get("frame_index", -1))
        if frame_index < 0 or frame_index >= len(frame_paths):
            continue
        if frame_index not in cache:
            cache[frame_index] = cv2.imread(str(frame_paths[frame_index]))
        image = cache[frame_index]
        if image is None:
            continue
        for detection in frame.get("detections", []) or []:
            bbox = detection.get("bbox_xyxy")
            if bbox is None:
                continue
            descriptor = appearance_descriptor(image, bbox)
            if descriptor is None:
                continue
            detection["appearance"] = descriptor
            detection["appearance_kind"] = DESCRIPTOR_KIND
    model = output.setdefault("model", {})
    model["appearance_augmentation"] = {
        "kind": DESCRIPTOR_KIND,
        "padding_fraction": 0.10,
        "learned": False,
        "note": "Identity cue only; not a detector confidence and not a metric-geometry estimate.",
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, action="append")
    args = parser.parse_args()

    frame_paths = sorted((args.benchmark / "frames").glob("frame_*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No canonical frames found under {args.benchmark / 'frames'}")
    if args.output and len(args.output) != len(args.prediction):
        parser.error("--output count must match --prediction count")
    frame_cache: dict[int, np.ndarray | None] = {}
    for index, prediction in enumerate(args.prediction):
        payload = json.loads(prediction.read_text(encoding="utf-8"))
        augmented = augment_payload(payload, frame_paths, frame_cache)
        destination = (
            args.output[index]
            if args.output
            else prediction.with_name(prediction.stem + "_appearance_v0.json")
        )
        destination.write_text(json.dumps(augmented, ensure_ascii=False, indent=2), encoding="utf-8")
        print(destination)


if __name__ == "__main__":
    main()
