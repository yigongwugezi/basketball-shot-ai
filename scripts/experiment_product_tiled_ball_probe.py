"""Development-only probe: compare full-frame and tiled Release Ball V2 detections."""

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/FROZEN_CLEAN25.json")
NIGHT = Path(r"local/data/raw/selected_shot_material/clips/immersive_free_throw_0008_0013.mp4")
MODEL = ROOT / "runs/detect/release_ball_v2/weights/best.pt"
OUTPUT = ROOT / "artifacts/product_tiled_ball_probe_20260921.json"


def frames_at(video_path, indices):
    capture = cv2.VideoCapture(str(video_path))
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                yield index, frame
    finally:
        capture.release()


def boxes(result, offset=(0, 0)):
    found = []
    for box in result.boxes:
        if int(box.cls[0]) != 0:
            continue
        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        found.append({
            "bbox": [round(x1 + offset[0], 2), round(y1 + offset[1], 2),
                     round(x2 + offset[0], 2), round(y2 + offset[1], 2)],
            "confidence": round(float(box.conf[0]), 4),
        })
    return found


def crop_grid(frame, overlapping=False):
    height, width = frame.shape[:2]
    if overlapping:
        crop_width, crop_height = round(width * 0.45), round(height * 0.67)
        xs = [0, (width - crop_width) // 2, width - crop_width]
        ys = [0, height - crop_height]
        windows = [(x, y, x + crop_width, y + crop_height) for y in ys for x in xs]
    else:
        windows = [(width * col // 3, height * row // 2,
                    width * (col + 1) // 3, height * (row + 1) // 2)
                   for row in range(2) for col in range(3)]
    return [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in windows], [(x1, y1) for x1, y1, _, _ in windows]


def main():
    cases = {item["clean_case_id"]: Path(item["candidate_clip_path"])
             for item in json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]}
    targets = {
        "CLEAN25_PROVISIONAL_06": (cases["CLEAN25_PROVISIONAL_06"], range(36, 81, 2)),
        "CLEAN25_PROVISIONAL_24": (cases["CLEAN25_PROVISIONAL_24"], range(42, 58, 3)),
        "SRC_IMMERSIVE_NIGHT": (NIGHT, range(98, 113, 2)),
    }
    model = YOLO(str(MODEL))
    output = {"method": "3x2 tiles with/without overlap, imgsz=640, conf=0.05; full frame imgsz=1280 same conf", "cases": {}}
    for name, (path, indices) in targets.items():
        rows = []
        for index, frame in frames_at(path, indices):
            height, width = frame.shape[:2]
            full = model.predict(frame, imgsz=1280, conf=0.05, device="0", verbose=False)[0]
            crops, offsets = crop_grid(frame)
            tiled = model.predict(crops, imgsz=640, conf=0.05, device="0", verbose=False)
            overlap_crops, overlap_offsets = crop_grid(frame, overlapping=True)
            overlap = model.predict(overlap_crops, imgsz=640, conf=0.05, device="0", verbose=False)
            rows.append({"frame": index, "full": boxes(full),
                         "tiles": [box for result, offset in zip(tiled, offsets)
                                   for box in boxes(result, offset)],
                         "overlap_tiles": [box for result, offset in zip(overlap, overlap_offsets)
                                           for box in boxes(result, offset)]})
        output["cases"][name] = {"video": str(path), "frames": rows}
        print(name, "full", sum(len(row["full"]) for row in rows),
              "tiles", sum(len(row["tiles"]) for row in rows),
              "overlap", sum(len(row["overlap_tiles"]) for row in rows), flush=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    review = []
    for name, frame_numbers in (("CLEAN25_PROVISIONAL_06", (36, 42, 58, 68)),
                                ("SRC_IMMERSIVE_NIGHT", (100, 106))):
        case = output["cases"][name]
        rows = {row["frame"]: row for row in case["frames"]}
        for index, frame in frames_at(Path(case["video"]), frame_numbers):
            frame = cv2.resize(frame, (852, 480))
            for item in rows[index]["tiles"]:
                x1, y1, x2, y2 = [round(v) for v in item["bbox"]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f'{item["confidence"]:.2f}', (x1, max(y1 - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(frame, f'{name} f{index}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            review.append(frame)
    cv2.imwrite(str(OUTPUT.with_suffix(".png")), np.vstack(review))


if __name__ == "__main__":
    main()
