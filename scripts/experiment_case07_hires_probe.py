"""Development probe for full-frame high-resolution ball proposals in CLEAN25 case 7."""

import json
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/FROZEN_CLEAN25.json")
OUTPUT = ROOT / "artifacts/product_case07_hires_probe_20260921.json"


def read_frames(path, indices):
    capture = cv2.VideoCapture(str(path))
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                yield index, frame
    finally:
        capture.release()


def ball_boxes(result, class_id):
    return [{"bbox": [round(float(v), 2) for v in box.xyxy[0].tolist()],
             "confidence": round(float(box.conf[0]), 4)}
            for box in result.boxes if int(box.cls[0]) == class_id]


def main():
    cases = {item["clean_case_id"]: Path(item["candidate_clip_path"])
             for item in json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]}
    targets = {
        "CLEAN25_PROVISIONAL_07": (cases["CLEAN25_PROVISIONAL_07"], range(35, 71)),
        "CLEAN25_PROVISIONAL_24": (cases["CLEAN25_PROVISIONAL_24"], range(42, 58, 3)),
        "SRC_IMMERSIVE_NIGHT": (
            Path(r"local/data/raw/selected_shot_material/clips/immersive_free_throw_0008_0013.mp4"),
            range(100, 113, 2)),
    }
    models = {
        "specialist": (YOLO(str(ROOT / "runs/detect/release_ball_v2/weights/best.pt")), 0),
        "coco": (YOLO(str(ROOT / "yolo11n.pt")), 32),
    }
    output = {"settings": {"imgsz": 1280, "conf": 0.05}, "cases": {}}
    for name, (path, indices) in targets.items():
        frames = list(read_frames(path, indices))
        rows = [{"frame": index, "specialist": [], "coco": []} for index, _ in frames]
        for model_name, (model, class_id) in models.items():
            for start in range(0, len(frames), 8):
                batch = [frame for _, frame in frames[start:start + 8]]
                results = model.predict(batch, imgsz=1280, conf=0.05, classes=[class_id],
                                        device="0", verbose=False)
                for row, result in zip(rows[start:start + 8], results):
                    row[model_name] = ball_boxes(result, class_id)
        output["cases"][name] = {"video": str(path), "frames": rows}
        print(name, "specialist", sum(len(row["specialist"]) for row in rows),
              "coco", sum(len(row["coco"]) for row in rows), flush=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
