"""Development-only backward LK check from case 7's real f59 basketball box."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VIDEO = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/MINING/SRC_002/clips/SRC_002_C003.mp4")
OUTPUT = ROOT / "artifacts/product_case07_backward_lk_20260921.json"
FIRST, LAST = 35, 59
ANCHOR = (322.15, 65.51, 350.09, 93.61)
REVIEW = (59, 55, 50, 45, 40, 39)


def main():
    capture = cv2.VideoCapture(str(VIDEO))
    frames = {}
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, FIRST)
        for index in range(FIRST, LAST + 1):
            ok, frame = capture.read()
            if not ok:
                break
            frames[index] = frame
    finally:
        capture.release()
    if LAST not in frames:
        raise RuntimeError("Could not read anchor frame")
    gray = cv2.cvtColor(frames[LAST], cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    x1, y1, x2, y2 = [round(value) for value in ANCHOR]
    mask[y1:y2, x1:x2] = 255
    points = cv2.goodFeaturesToTrack(gray, maxCorners=25, qualityLevel=0.01,
                                    minDistance=2, mask=mask)
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
    rows = [{"frame": LAST, "center": center.tolist(), "tracked_points": len(points)}]
    for index in range(LAST - 1, FIRST - 1, -1):
        next_gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            gray, next_gray, points, None, winSize=(15, 15), maxLevel=2)
        good = status.reshape(-1).astype(bool) if status is not None else []
        if next_points is None or sum(good) < 3:
            rows.append({"frame": index, "status": "lost"})
            break
        motion = np.median((next_points - points).reshape(-1, 2)[good], axis=0)
        center += motion
        rows.append({"frame": index, "center": [round(float(v), 2) for v in center],
                     "tracked_points": int(sum(good)), "motion": [round(float(v), 2) for v in motion]})
        points = next_points[good].reshape(-1, 1, 2)
        gray = next_gray
    OUTPUT.write_text(json.dumps({"video": str(VIDEO), "anchor_bbox": ANCHOR,
                                  "rows": rows}, indent=2), encoding="utf-8")
    lookup = {row["frame"]: row for row in rows if "center" in row}
    review = []
    for index in REVIEW:
        frame = frames[index].copy()
        if index in lookup:
            x, y = [round(value) for value in lookup[index]["center"]]
            cv2.rectangle(frame, (x - 14, y - 14), (x + 14, y + 14), (0, 255, 0), 2)
        cv2.putText(frame, f"case07 f{index}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        review.append(frame)
    cv2.imwrite(str(OUTPUT.with_suffix(".png")), np.vstack(review))
    print("last", rows[-1], flush=True)


if __name__ == "__main__":
    main()
