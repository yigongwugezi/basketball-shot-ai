#!/usr/bin/env python3
"""Render crop-level QA for display-only low-evidence ball continuation."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_p_eye_product_v3 import full_pool, recover_supported_display_track
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate


ROOT = Path(r"local/data/benchmarks/P-EYE-01")
OUT = Path("artifacts/p_eye_supported_low_evidence_zoom_review_20260922.jpg")
SUMMARY_OUT = Path("artifacts/p_eye_supported_low_evidence_replay_v2_20260922.json")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(scope: str, case: int) -> tuple[Path, Path]:
    if scope == "clean":
        base = ROOT / "CLEAN25_V0" / "P_EYE_FIRST_PASS_V1" / f"CASE_{case:02d}"
        return base, base / "frames"
    base = ROOT / "FRESH_EXAM_V3_SOURCE_01" / "PREDICTIONS" / f"CASE_{case:02d}" / "A2_BASELINE"
    frames = ROOT / "FRESH_EXAM_V3_SOURCE_01" / "CASES" / f"FRESH25_V3_{case:02d}" / "frames"
    return base, frames


def crop(frame: np.ndarray, center: tuple[float, float], radius: int = 42) -> np.ndarray:
    x, y = map(int, map(round, center))
    padded = cv2.copyMakeBorder(frame, radius, radius, radius, radius, cv2.BORDER_CONSTANT)
    x += radius
    y += radius
    patch = padded[y - radius:y + radius, x - radius:x + radius].copy()
    return cv2.resize(patch, (252, 252), interpolation=cv2.INTER_NEAREST)


def panel(frame_path: Path, item: dict, label: str, color: tuple[int, int, int]) -> np.ndarray:
    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise FileNotFoundError(frame_path)
    view = crop(frame, (float(item["center_x_px"]), float(item["center_y_px"])))
    cv2.circle(view, (126, 126), 24, color, 5, cv2.LINE_AA)
    cv2.putText(view, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return view


def main() -> None:
    replay = load(Path("artifacts/p_eye_supported_low_evidence_replay_20260922.json"))
    rows = []
    summary = []
    for record in replay:
        if not record["display_frames"]:
            continue
        scope, case = record["set"], int(record["case"])
        base, frames = inputs(scope, case)
        x1 = load(base / "FIRST_PASS_X1.json")
        identity = load(base / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        release = load(base / "FIRST_PASS_X2_X2_2.json")
        recovered, _ = recover_supported_display_track(identity, full_pool(x1), tf_gate(identity, release), release)
        summary.append({
            "set": scope,
            "case": case,
            "qualification": tf_gate(identity, release)["status"],
            "display_count": len(recovered),
            "display_frames": [int(item["frame_index"]) for item in recovered],
        })
        direct = {
            int(item["frame_index"]): item
            for item in identity.get("track") or []
            if str(item.get("observation_type") or "").startswith("OBSERVED")
        }
        for item in recovered:
            frame = int(item["frame_index"])
            previous = max(index for index in direct if index < frame)
            following = min(index for index in direct if index > frame)
            left = panel(frames / f"frame_{previous:06d}.jpg", direct[previous], f"direct f{previous}", (255, 150, 40))
            middle = panel(frames / f"frame_{frame:06d}.jpg", item, f"candidate f{frame}", (0, 220, 255))
            right = panel(frames / f"frame_{following:06d}.jpg", direct[following], f"direct f{following}", (255, 150, 40))
            row = np.hstack([left, middle, right])
            header = np.zeros((38, row.shape[1], 3), dtype=np.uint8)
            cv2.putText(header, f"{scope.upper()} {case:02d} - {previous} / {frame} / {following}",
                        (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
            rows.append(np.vstack([header, row]))
    if not rows:
        raise RuntimeError("No recovered points to review")
    width = max(row.shape[1] for row in rows)
    rows = [cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT) for row in rows]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUT.resolve())
    print(SUMMARY_OUT.resolve())


if __name__ == "__main__":
    main()
