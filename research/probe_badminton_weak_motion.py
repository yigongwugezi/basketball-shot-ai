"""Diagnostic: does local frame change rank public weak ball candidates?"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score


root = Path("local/research/WASB_BADMINTON_DEV_20261003")
for match in ("match7", "match10"):
    base = json.loads((root / f"{match}_full_thr05_predictions.json").read_text())
    weak = json.loads((root / f"{match}_full_thr03_predictions.json").read_text())
    assert len(base) == len(weak)
    records = []
    offset = 0
    for label_path in sorted((root / "datasets/badminton" / match / "csv").glob("*_ball.csv")):
        labels = list(csv.DictReader(label_path.open(encoding="utf-8-sig")))
        count = len(labels) // 3 * 3  # Released WASB Step=3 evaluates this prefix.
        clip = label_path.name.removesuffix("_ball.csv")
        frame_dir = root / "datasets/badminton" / match / "frame" / clip
        for i in range(count):
            old, new = base[offset + i], weak[offset + i]
            if old["pred_xy"] is not None or new["pred_xy"] is None:
                continue
            gt = new["gt_xy"]
            correct = int(gt is not None and np.linalg.norm(np.array(new["pred_xy"]) - gt) < 4)
            xy = tuple(map(float, new["pred_xy"]))
            patches = []
            for j in (max(0, i - 1), i, min(len(labels) - 1, i + 1)):
                image = cv2.imread(str(frame_dir / f"{j:05d}.png"), cv2.IMREAD_GRAYSCALE)
                assert image is not None, (match, clip, j)
                patches.append(cv2.getRectSubPix(image, (33, 33), xy).astype(np.float32))
            earlier = np.abs(patches[1] - patches[0])
            later = np.abs(patches[1] - patches[2])
            center = np.minimum(earlier, later)[12:21, 12:21].mean()
            ring = np.minimum(earlier, later)[[0, 1, 2, 30, 31, 32], :].mean()
            records.append({"clip": clip, "frame": i, "gt_present": gt is not None,
                            "correct_4px": correct,
                            "motion_score": round(float(center - ring), 6),
                            "blob_score": new["pred_score"]})
        offset += count
    assert offset == len(base) and records
    y = [item["correct_4px"] for item in records]
    score = [item["motion_score"] for item in records]
    result = {"match": match, "candidate_count": len(records), "correct_count": sum(y),
              "motion_roc_auc": roc_auc_score(y, score), "candidates": records}
    path = root / f"{match}_weak_motion_diagnostic.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(match, "n", len(records), "correct", sum(y), "motion ROC-AUC", result["motion_roc_auc"])
