"""Count model ball proposals near human release on the frozen Fresh V3 clips."""

import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from scripts.evaluate_product_release_candidates import fresh_cases


ROOT = Path(__file__).resolve().parents[1]
EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUTPUT = ROOT / "artifacts/product_fresh_release_ball_presence_corrected_20260921.json"


def main():
    labels = json.loads((EXAM / "FRESH_V3_RELEASE_GT_V1.json").read_text(encoding="utf-8"))
    frozen = json.loads((EXAM / "FROZEN_FRESH25.json").read_text(encoding="utf-8"))
    cases = fresh_cases(labels, frozen)
    specialist = YOLO(str(ROOT / "runs/detect/release_ball_v2/weights/best.pt"))
    coco = YOLO(str(ROOT / "yolo11n.pt"))
    rows = []
    for case in cases:
        release = case["release_frame"]
        if release is None:
            continue
        capture = cv2.VideoCapture(str(case["clip"]))
        frames = []
        try:
            for index in range(max(0, release - 3), release + 4):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if ok:
                    frames.append((index, frame))
        finally:
            capture.release()
        images = [frame for _, frame in frames]
        specialist_results = specialist.predict(images, imgsz=640, conf=0.25,
                                                classes=[0], device="0", verbose=False)
        general_results = coco.predict(images, imgsz=640, conf=0.10,
                                       classes=[32], device="0", verbose=False)
        found = []
        for (index, _), spec, general in zip(frames, specialist_results, general_results):
            found.append({"frame": index, "specialist_count": len(spec.boxes),
                          "general_count": len(general.boxes)})
        rows.append({"case": case["case"], "candidate_id": case["candidate_id"],
                     "clip_sha256": case["clip_sha256"], "release_frame": release,
                     "frames": found})
    summary = {
        "eligible_count": len(rows),
        "specialist_any": sum(any(f["specialist_count"] for f in row["frames"]) for row in rows),
        "general_any": sum(any(f["general_count"] for f in row["frames"]) for row in rows),
        "either_any": sum(any(f["specialist_count"] or f["general_count"]
                              for f in row["frames"]) for row in rows),
    }
    OUTPUT.write_text(json.dumps({"settings": {"specialist_conf": 0.25,
                                               "general_conf": 0.10, "imgsz": 640,
                                               "release_window": [-3, 3]},
                                  "summary": summary, "cases": rows},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
