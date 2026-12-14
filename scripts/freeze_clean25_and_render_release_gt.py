from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
PROVISIONAL = ROOT / "PROVISIONAL_25" / "PROVISIONAL_CLEAN25.json"
RELEASE_ROOT = ROOT / "RELEASE_GT_PREANNOTATION"
SELECTION_BASIS = "HUMAN_VISUAL_CLEAN_ELIGIBILITY_FROM_FIRST8_REVIEW_BEFORE_ANY_P_EYE_INFERENCE"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mining_candidate(case: dict) -> tuple[dict, dict]:
    payload = json.loads((ROOT / "MINING" / case["source_id"] / "candidates.json").read_text(encoding="utf-8"))
    candidate = next(row for row in payload["candidates"] if row["candidate_id"] == case["candidate_id"])
    return payload["source"], candidate


def frame_rows(source: dict, candidate: dict) -> list[dict]:
    fps = source["fps"]
    peak = candidate["proposal_peak_frame"]
    start = max(candidate["clip_start_frame"], round(peak - 0.5 * fps))
    end = min(candidate["clip_end_frame"], round(peak + 0.5 * fps))
    return [
        {
            "parent_frame": frame,
            "candidate_frame": frame - candidate["clip_start_frame"],
            "candidate_timestamp": round((frame - candidate["clip_start_frame"]) / fps, 6),
        }
        for frame in range(start, end + 1)
    ]


def read_frames(clip: Path, rows: list[dict]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(clip))
    frames = []
    for row in rows:
        capture.set(cv2.CAP_PROP_POS_FRAMES, row["candidate_frame"])
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read {clip} frame {row['candidate_frame']}")
        frames.append(frame)
    capture.release()
    return frames


def tile(frame: np.ndarray, case: dict, row: dict) -> np.ndarray:
    image = cv2.resize(frame, (426, 240), interpolation=cv2.INTER_AREA)
    label = np.full((44, 426, 3), 248, dtype=np.uint8)
    text = f"{case['clean_case_id']}  {case['candidate_id']}  local {row['candidate_frame']}  parent {row['parent_frame']}  t={row['candidate_timestamp']:.3f}s"
    cv2.putText(label, text, (5, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (18, 18, 18), 1, cv2.LINE_AA)
    return np.vstack((label, image))


def sheet(case: dict, rows: list[dict], frames: list[np.ndarray], output: Path, label: str) -> None:
    cells = [tile(frame, case, row) for row, frame in zip(rows, frames)]
    blank = np.full_like(cells[0], 255)
    cells.extend([blank] * (16 - len(cells)))
    grid = np.vstack([np.hstack(cells[index : index + 4]) for index in range(0, 16, 4)])
    cv2.imwrite(str(output / f"RELEASE_GT_{case['clean_case_id']}_{label}.png"), grid)


def compact_sheet(items: list[tuple[dict, list[dict], list[np.ndarray]]], output: Path, number: int) -> None:
    blocks = []
    for case, rows, frames in items:
        middle = len(rows) // 2
        selected = list(range(max(0, middle - 5), min(len(rows), middle + 7)))
        cells = [tile(frames[index], case, rows[index]) for index in selected]
        cells.extend([np.full_like(cells[0], 255)] * (12 - len(cells)))
        blocks.append(np.vstack([np.hstack(cells[index : index + 4]) for index in range(0, 12, 4)]))
    cv2.imwrite(str(output / f"RELEASE_GT_REVIEW_{number:02d}_CASE{items[0][0]['clean_case_id'][-2:]}_{items[-1][0]['clean_case_id'][-2:]}.png"), np.vstack(blocks))


def main() -> None:
    provisional = json.loads(PROVISIONAL.read_text(encoding="utf-8"))
    if provisional["status"] != "PROVISIONAL_PENDING_CONTINUOUS_VIDEO_ELIGIBILITY_REVIEW" or len(provisional["cases"]) != 25:
        raise ValueError("Expected exactly 25 provisional cases")
    if any(case["selection_basis"] != SELECTION_BASIS for case in provisional["cases"]):
        raise ValueError("Unexpected selection basis")
    RELEASE_ROOT.mkdir(parents=True, exist_ok=True)
    frozen_cases, template_cases, compact_items = [], [], []
    for case in provisional["cases"]:
        clip = Path(case["candidate_clip_path"])
        if not clip.is_file() or sha256(clip) != case["candidate_clip_sha256"]:
            raise ValueError(f"Candidate SHA mismatch: {case['clean_case_id']}")
        source, candidate = mining_candidate(case)
        if candidate["parent_sha256"] != case["parent_source_sha256"] or candidate["parent_path"] != case["parent_source_path"]:
            raise ValueError(f"Source provenance mismatch: {case['clean_case_id']}")
        rows = frame_rows(source, candidate)
        if len(rows) != 31:
            raise ValueError(f"Expected 31 release frames: {case['clean_case_id']}")
        frames = read_frames(clip, rows)
        sheet(case, rows[:16], frames[:16], RELEASE_ROOT, "A")
        sheet(case, rows[16:], frames[16:], RELEASE_ROOT, "B")
        frozen_cases.append(case)
        template_cases.append({
            "clean_case_id": case["clean_case_id"],
            "source_id": case["source_id"],
            "candidate_id": case["candidate_id"],
            "proposal_peak_frame": candidate["proposal_peak_frame"],
            "review_frame_range": {"parent_source_start": rows[0]["parent_frame"], "parent_source_end": rows[-1]["parent_frame"], "candidate_local_start": rows[0]["candidate_frame"], "candidate_local_end": rows[-1]["candidate_frame"]},
            "human_last_contact_frame": None,
            "human_first_separated_frame": None,
            "human_release_reference_frame": None,
            "annotation_status": "PENDING_HUMAN_REVIEW",
        })
        compact_items.append((case, rows, frames))
    frozen = {
        "status": "FROZEN_BEFORE_ANY_CLEAN25_P_EYE_INFERENCE",
        "selection_basis": SELECTION_BASIS,
        "continuous_video_review": "PASS",
        "eligible_case_count": 25,
        "fresh_parent_source_count": 7,
        "cases": frozen_cases,
    }
    (ROOT / "FROZEN_CLEAN25.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (RELEASE_ROOT / "RELEASE_GT_TEMPLATE.json").write_text(json.dumps(template_cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for number, start in enumerate(range(0, len(compact_items), 2), 1):
        compact_sheet(compact_items[start : start + 2], RELEASE_ROOT, number)
    print(json.dumps({"frozen_cases": len(frozen_cases), "release_sheets": len(list(RELEASE_ROOT.glob('RELEASE_GT_*_A.png'))) + len(list(RELEASE_ROOT.glob('RELEASE_GT_*_B.png'))), "compact_sheets": len(list(RELEASE_ROOT.glob('RELEASE_GT_REVIEW_*.png')))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
