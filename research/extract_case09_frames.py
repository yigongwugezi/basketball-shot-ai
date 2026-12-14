"""Extract burned case 9 frames for direct human review."""

from pathlib import Path
import json

import cv2


VIDEO = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/MINING/SRC_003/clips/SRC_003_C001.mp4")
OUT = Path(__file__).resolve().parent / "case09_frames"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO))
    try:
        for frame_id in range(68):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Read failed at {frame_id}")
            if 43 <= frame_id <= 52 or frame_id in {57, 64, 67}:
                cv2.imwrite(str(OUT / f"f{frame_id:03}.png"), image)
                crop = image[85:205, 380:455]
                cv2.imwrite(str(OUT / f"f{frame_id:03}_hoop_zoom.png"), cv2.resize(crop, None, fx=4, fy=4))
                if frame_id == 45:
                    snapshot = json.loads((OUT.parent / "clean25_failure_candidate_snapshot_2026-09-21.json").read_text(encoding="utf-8"))
                    selected = next(x["selected"] for x in snapshot["CLEAN25_PROVISIONAL_09"]["frames"] if x["frame"] == 45)
                    annotated = image.copy()
                    x1, y1, x2, y2 = map(int, selected["bbox"])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(annotated, "PRODUCT SELECTED", (x1 + 15, y2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                    cv2.circle(annotated, (417, 165), 8, (0, 255, 0), 2)
                    cv2.putText(annotated, "RF-DETR LABELED BALL", (445, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    cv2.imwrite(str(OUT / "f045_candidate_comparison.png"), annotated)
    finally:
        capture.release()
