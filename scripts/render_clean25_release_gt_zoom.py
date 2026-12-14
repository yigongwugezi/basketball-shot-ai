from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


REPO = Path(__file__).resolve().parents[1]
ROOT = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
RELEASE_ROOT = ROOT / "RELEASE_GT_PREANNOTATION"
ZOOM_ROOT = RELEASE_ROOT / "ZOOM_MATERIAL"
STRIP_ROOT = ZOOM_ROOT / "CONTACT_STRIPS"
CELL_WIDTH, DISPLAY_HEIGHT, LABEL_HEIGHT = 600, 520, 42
WINDOW_RADIUS = 8


def candidate_for(case: dict) -> tuple[dict, dict]:
    payload = json.loads((ROOT / "MINING" / case["source_id"] / "candidates.json").read_text(encoding="utf-8"))
    candidate = next(row for row in payload["candidates"] if row["candidate_id"] == case["candidate_id"])
    return payload["source"], candidate


def window_rows(source: dict, candidate: dict) -> list[dict]:
    peak = candidate["proposal_peak_frame"]
    start = max(candidate["clip_start_frame"], peak - WINDOW_RADIUS)
    end = min(candidate["clip_end_frame"], peak + WINDOW_RADIUS)
    if end - start + 1 != 17:
        raise ValueError(f"Expected fixed 17-frame window: {candidate['candidate_id']}")
    return [
        {"parent_frame": frame, "local_frame": frame - candidate["clip_start_frame"], "timestamp": round((frame - candidate["clip_start_frame"]) / source["fps"], 6)}
        for frame in range(start, end + 1)
    ]


def frames_for(clip: Path, rows: list[dict]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(clip))
    frames = []
    for row in rows:
        capture.set(cv2.CAP_PROP_POS_FRAMES, row["local_frame"])
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Missing clip frame {row['local_frame']}: {clip}")
        frames.append(frame)
    capture.release()
    return frames


def primary_pose(result: object) -> tuple[np.ndarray, np.ndarray] | None:
    if result.boxes is None or result.keypoints is None or not len(result.boxes):
        return None
    boxes = np.asarray(result.boxes.xyxy.cpu(), dtype=float)
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    index = int(np.argmax(areas))
    points = np.asarray(result.keypoints.xy[index].cpu(), dtype=float)
    scores = np.asarray(result.keypoints.conf[index].cpu(), dtype=float) if result.keypoints.conf is not None else np.ones(len(points))
    return boxes[index], np.column_stack((points, scores))


def fixed_roi(frames: list[np.ndarray], model: YOLO) -> tuple[int, int, int, int]:
    poses = [primary_pose(result) for result in model.predict(frames, imgsz=640, conf=0.20, verbose=False, device="cpu")]
    valid = [pose for pose in poses if pose is not None]
    if len(valid) < 3:
        raise ValueError("Insufficient pose-only evidence for a fixed shooter ROI")
    boxes = np.asarray([pose[0] for pose in valid], dtype=float)
    points = [pose[1] for pose in valid]
    widths = boxes[:, 2] - boxes[:, 0]
    centers = (boxes[:, 0] + boxes[:, 2]) / 2
    body_width = float(np.median(widths))
    center_x = float(np.median(centers))
    head_y, shoulder_y = [], []
    for pose in points:
        if pose[0, 2] >= 0.25:
            head_y.append(float(pose[0, 1]))
        shoulder_points = [pose[index, 1] for index in (5, 6) if pose[index, 2] >= 0.25]
        if shoulder_points:
            shoulder_y.append(float(np.mean(shoulder_points)))
    if not head_y or not shoulder_y:
        raise ValueError("Pose lacks head or shoulder evidence for crop")
    left, right = center_x - 0.9 * body_width, center_x + 0.9 * body_width
    top = float(np.median(head_y)) - 1.5 * body_width
    bottom = float(np.median(shoulder_y)) + 1.5 * body_width
    height, width = frames[0].shape[:2]
    x1, x2 = max(0, int(np.floor(left))), min(width, int(np.ceil(right)))
    y1, y2 = max(0, int(np.floor(top))), min(height, int(np.ceil(bottom)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid pose-only ROI")
    return x1, y1, x2, y2


def tile(frame: np.ndarray, roi: tuple[int, int, int, int], case: dict, row: dict) -> np.ndarray:
    x1, y1, x2, y2 = roi
    crop = frame[y1:y2, x1:x2]
    scale = DISPLAY_HEIGHT / crop.shape[0]
    width = max(1, round(crop.shape[1] * scale))
    enlarged = cv2.resize(crop, (width, DISPLAY_HEIGHT), interpolation=cv2.INTER_CUBIC)
    image = np.zeros((DISPLAY_HEIGHT, CELL_WIDTH, 3), dtype=np.uint8)
    offset = (CELL_WIDTH - width) // 2
    image[:, offset : offset + width] = enlarged
    label = np.full((LABEL_HEIGHT, CELL_WIDTH, 3), 248, dtype=np.uint8)
    text = f"CASE {case['clean_case_id'][-2:]}  {case['source_id']}  {case['candidate_id']}  local {row['local_frame']}  parent {row['parent_frame']}  t={row['timestamp']:.3f}s"
    cv2.putText(label, text, (7, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (15, 15, 15), 1, cv2.LINE_AA)
    return np.vstack((label, image))


def grid(cells: list[np.ndarray]) -> np.ndarray:
    blank = np.full_like(cells[0], 255)
    first = cells[:9] + [blank] * (9 - len(cells[:9]))
    second = cells[9:] + [blank] * (9 - len(cells[9:]))
    return np.vstack((np.hstack(first), np.hstack(second)))


def main() -> None:
    frozen = json.loads((ROOT / "FROZEN_CLEAN25.json").read_text(encoding="utf-8"))
    template = json.loads((RELEASE_ROOT / "RELEASE_GT_TEMPLATE.json").read_text(encoding="utf-8"))
    if frozen["status"] != "FROZEN_BEFORE_ANY_CLEAN25_P_EYE_INFERENCE" or len(frozen["cases"]) != 25:
        raise ValueError("Frozen CLEAN-25 contract missing")
    if any(any(item[key] is not None for key in ("human_last_contact_frame", "human_first_separated_frame", "human_release_reference_frame")) for item in template):
        raise ValueError("GT template must remain unannotated")
    ZOOM_ROOT.mkdir(parents=True, exist_ok=True)
    STRIP_ROOT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(REPO / "yolo11n-pose.pt"))
    items = []
    for case in frozen["cases"]:
        source, candidate = candidate_for(case)
        rows = window_rows(source, candidate)
        frames = frames_for(Path(case["candidate_clip_path"]), rows)
        roi = fixed_roi(frames, model)
        cells = [tile(frame, roi, case, row) for frame, row in zip(frames, rows)]
        cv2.imwrite(str(STRIP_ROOT / f"CONTACT_STRIP_CASE_{case['clean_case_id'][-2:]}.png"), grid(cells))
        items.append((case, cells))
    for group_number, start in enumerate(range(0, 25, 5), 1):
        group = items[start : start + 5]
        for suffix, part in zip(("A", "B"), (group[:3], group[3:])):
            if not part:
                continue
            image = np.vstack([grid(cells) for _, cells in part])
            first, last = part[0][0]["clean_case_id"][-2:], part[-1][0]["clean_case_id"][-2:]
            cv2.imwrite(str(ZOOM_ROOT / f"RELEASE_GT_ZOOM_{group_number:02d}{suffix}_CASE{first}_{last}.png"), image)
    print(json.dumps({"cases": len(items), "contact_strips": len(list(STRIP_ROOT.glob('CONTACT_STRIP_CASE_*.png'))), "zoom_sheets": len(list(ZOOM_ROOT.glob('RELEASE_GT_ZOOM_*.png'))), "p_eye_inference_run": False}))


if __name__ == "__main__":
    main()
