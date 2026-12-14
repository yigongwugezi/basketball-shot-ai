from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
OUTPUT = ROOT / "PROVISIONAL_25"
SELECTION_BASIS = "HUMAN_VISUAL_CLEAN_ELIGIBILITY_FROM_FIRST8_REVIEW_BEFORE_ANY_P_EYE_INFERENCE"
SELECTED = [
    ("SRC_001", "C001"), ("SRC_001", "C002"), ("SRC_001", "C003"), ("SRC_001", "C004"),
    ("SRC_002", "C001"), ("SRC_002", "C002"), ("SRC_002", "C003"), ("SRC_002", "C004"),
    ("SRC_003", "C001"), ("SRC_003", "C002"), ("SRC_003", "C003"), ("SRC_003", "C004"),
    ("SRC_005", "C001"), ("SRC_005", "C002"), ("SRC_005", "C003"), ("SRC_005", "C004"),
    ("SRC_006", "C003"), ("SRC_006", "C004"), ("SRC_006", "C005"),
    ("SRC_007", "C004"), ("SRC_007", "C005"), ("SRC_007", "C006"),
    ("SRC_009", "C001"), ("SRC_009", "C002"), ("SRC_009", "C003"),
]
FPS, WIDTH, HEIGHT = 30.0, 852, 480
TITLE_FRAMES, BLACK_FRAMES = 24, 6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def title_card(case_number: int, source_id: str, candidate_id: str, start: float, end: float) -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    lines = [f"CLEAN CASE {case_number:02d}/25", f"{source_id} {candidate_id}", f"original time range: {start:.3f}s - {end:.3f}s"]
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (80, 150 + index * 78), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (235, 235, 235), 2, cv2.LINE_AA)
    return frame


def canvas(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if height > HEIGHT or width > WIDTH:
        raise ValueError(f"Candidate exceeds review canvas: {width}x{height}")
    result = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x, y = (WIDTH - width) // 2, (HEIGHT - height) // 2
    result[y : y + height, x : x + width] = frame
    return result


def candidates() -> list[dict]:
    selected = []
    loaded: dict[str, dict] = {}
    for source_id, suffix in SELECTED:
        if source_id not in loaded:
            loaded[source_id] = json.loads((ROOT / "MINING" / source_id / "candidates.json").read_text(encoding="utf-8"))
        payload = loaded[source_id]
        if not payload["source"]["fresh_candidate"]:
            raise ValueError(f"Non-fresh source selected: {source_id}")
        candidate_id = f"{source_id}_{suffix}"
        candidate = next((row for row in payload["candidates"] if row["candidate_id"] == candidate_id), None)
        if candidate is None:
            raise ValueError(f"Missing selected candidate: {candidate_id}")
        clip = Path(candidate["clip_path"])
        if not clip.is_file():
            raise ValueError(f"Missing candidate clip: {clip}")
        selected.append({"source": payload["source"], "candidate": candidate, "clip": clip})
    if len(selected) != 25 or len({row["candidate"]["candidate_id"] for row in selected}) != 25:
        raise ValueError("Selection must contain exactly 25 unique candidates")
    return selected


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = candidates()
    manifest_cases, mapping = [], []
    video_path = OUTPUT / "CLEAN25_PROVISIONAL_ELIGIBILITY_REVIEW.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not open provisional review video")
    frame_cursor = 0
    try:
        for case_number, row in enumerate(selected, 1):
            source, candidate, clip = row["source"], row["candidate"], row["clip"]
            clean_case_id = f"CLEAN25_PROVISIONAL_{case_number:02d}"
            review_start = frame_cursor / FPS
            card = title_card(case_number, source["source_id"], candidate["candidate_id"], candidate["clip_start_time"], candidate["clip_end_time"])
            for _ in range(TITLE_FRAMES):
                writer.write(card)
            frame_cursor += TITLE_FRAMES
            capture = cv2.VideoCapture(str(clip))
            if not capture.isOpened():
                raise ValueError(f"Could not open candidate clip: {clip}")
            clip_frames = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(canvas(frame))
                clip_frames += 1
            capture.release()
            if clip_frames == 0:
                raise ValueError(f"Candidate clip has no frames: {clip}")
            frame_cursor += clip_frames
            review_end = frame_cursor / FPS
            for _ in range(BLACK_FRAMES):
                writer.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
            frame_cursor += BLACK_FRAMES
            manifest_cases.append({
                "clean_case_id": clean_case_id,
                "source_id": source["source_id"],
                "candidate_id": candidate["candidate_id"],
                "parent_source_path": candidate["parent_path"],
                "parent_source_sha256": candidate["parent_sha256"],
                "candidate_clip_path": str(clip),
                "candidate_clip_sha256": sha256(clip),
                "clip_start_time": candidate["clip_start_time"],
                "clip_end_time": candidate["clip_end_time"],
                "proposal_peak_time": candidate["proposal_peak_time"],
                "selection_basis": SELECTION_BASIS,
            })
            mapping.append({
                "review_case_number": case_number,
                "clean_case_id": clean_case_id,
                "source_id": source["source_id"],
                "candidate_id": candidate["candidate_id"],
                "review_video_start_time": round(review_start, 6),
                "review_video_end_time": round(review_end, 6),
                "original_clip_start_time": candidate["clip_start_time"],
                "original_clip_end_time": candidate["clip_end_time"],
            })
    finally:
        writer.release()
    manifest = {
        "status": "PROVISIONAL_PENDING_CONTINUOUS_VIDEO_ELIGIBILITY_REVIEW",
        "selection_basis": SELECTION_BASIS,
        "candidate_count": len(manifest_cases),
        "cases": manifest_cases,
    }
    (OUTPUT / "PROVISIONAL_CLEAN25.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "PROVISIONAL_REVIEW_MAPPING.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(manifest_cases), "review_video": str(video_path), "review_video_bytes": video_path.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
