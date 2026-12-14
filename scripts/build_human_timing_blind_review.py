from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "pending_blind_review_20260930" / "manifest.json"
REPORT_DIRS = (
    ROOT / "artifacts" / "pending_product_p_eye_20261001" / "reports",
    ROOT / "artifacts" / "pending_product_batch_20260930" / "reports",
)
OUTPUT = ROOT / "artifacts" / "human_timing_blind_review_20261003"
SHEETS = tuple(range(1, 66, 4))
OFFSETS = tuple(range(-30, 4, 3))
SIZE = (200, 113)


def load_report(stem: str) -> dict | None:
    for directory in REPORT_DIRS:
        path = directory / f"{stem}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def crop_box(report: dict, indices: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    wanted = set(indices)
    points = []
    for frame in report.get("dense_ball_observations", {}).get("frames", []):
        if frame.get("frame_index") not in wanted:
            continue
        for point in (frame.get("pose") or {}).get("keypoints", []):
            if point.get("confidence", 0) >= .3:
                points.append((float(point["x"]), float(point["y"])))
        ball = frame.get("selected_ball_observation")
        if ball:
            points.append((float(ball["center_x_px"]), float(ball["center_y_px"])))
    if not points:
        return 0, 0, width, height
    xs, ys = zip(*points)
    center_x, center_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    crop_height = min(height, max(160.0, (max(ys) - min(ys)) * 1.45))
    crop_width = min(width, max(crop_height * 1.05, (max(xs) - min(xs)) * 1.35))
    left = max(0, min(width - crop_width, center_x - crop_width / 2))
    top = max(0, min(height - crop_height, center_y - crop_height / 2))
    return round(left), round(top), round(left + crop_width), round(top + crop_height)


def render_row(video: Path, center: int, report: dict) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    indices = [max(0, min(frame_count - 1, center + offset)) for offset in OFFSETS]
    left, top, right, bottom = crop_box(report, indices, width, height)
    tiles = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        frame = cv2.resize(frame[top:bottom, left:right], SIZE, interpolation=cv2.INTER_AREA) if ok else np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        cv2.rectangle(frame, (0, 0), (58, 20), (0, 0, 0), -1)
        cv2.putText(frame, f"f{index}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .42, (90, 255, 170), 1, cv2.LINE_AA)
        tiles.append(frame)
    capture.release()
    strip = np.hstack(tiles)
    header = np.full((30, strip.shape[1], 3), 24, np.uint8)
    cv2.putText(header, video.name, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([header, strip])


def main() -> None:
    manifest = json.loads(SOURCE.read_text(encoding="utf-8"))
    selected = [item for item in manifest["videos"] if item["sheet"] in SHEETS]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    written = []
    for sheet in SHEETS:
        rows = []
        items = []
        for item in (entry for entry in selected if entry["sheet"] == sheet):
            stem = Path(item["file"]).stem
            report = load_report(stem)
            center = report.get("action_sequence", {}).get("release_frame") if report else None
            if not isinstance(center, (int, float)):
                continue
            center = int(center)
            rows.append(render_row(Path(item["path"]), center, report))
            items.append({"file": item["file"], "release_frame_for_localization_only": center})
        if not rows:
            continue
        destination = OUTPUT / f"timing_sheet_{sheet:03d}.jpg"
        assert cv2.imwrite(str(destination), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        written.extend(items)
    (OUTPUT / "manifest.json").write_text(json.dumps({"videos": written}, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(written) >= 60
    print(json.dumps({"videos": len(written), "sheets": len(SHEETS), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
