"""Cache fixed WASB/frame-difference candidates and label-free motion features."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from eval_wasb_frame_difference_centroid import corrected, frames_from_paths, frames_from_video


DEV = Path("local/research/WASB_BADMINTON_DEV_20261003")
RV = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
RV_DATA = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton")


def extract(predictions, frames, labels=None):
    result = []
    iterator = iter(frames)
    prev = None
    cur = next(iterator)
    nxt = next(iterator, None)
    for t, row in enumerate(predictions):
        assert cur is not None
        p = row["pred_xy"]
        gt = labels.get(t, "skip") if labels is not None else row["gt_xy"]
        if gt != "skip":
            q = corrected(p, prev, cur, nxt if t + 1 < len(predictions) else None)
            p0 = predictions[t - 1]["pred_xy"] if t else None
            p2 = predictions[t + 1]["pred_xy"] if t + 1 < len(predictions) else None
            projection = None
            if p is not None and q is not None and p0 is not None and p2 is not None:
                velocity = (np.asarray(p2) - p0) / 2
                speed = float(np.linalg.norm(velocity))
                if speed > 1e-6:
                    projection = float(np.dot(np.asarray(q) - p, velocity) / speed)
            result.append({"t": t, "gt_xy": gt, "pred_xy": p,
                           "candidate_xy": q, "along_velocity_px": projection})
        prev, cur = cur, nxt
        nxt = next(iterator, None)
    if hasattr(iterator, "close"):
        iterator.close()
    return result


source = sys.argv[1]
all_rows = []
if source in ("match7", "match10"):
    predictions = json.loads((DEV / f"{source}_full_thr03_predictions.json").read_text())
    start = 0
    for csv_path in sorted((DEV / "datasets/badminton" / source / "csv").glob("*.csv")):
        n = len(list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))) // 3 * 3
        paths = sorted((csv_path.parent.parent / "frame" / csv_path.stem.removesuffix("_ball")).glob("*.png"))
        assert len(paths) >= n
        all_rows.extend(extract(predictions[start:start + n], frames_from_paths(paths[:n])))
        start += n
    assert start == len(predictions) == len(all_rows)
else:
    assert source in {f"match{x}_000" for x in (140, 141, 142, 143, 144, 145, 151, 153, 154, 173)}
    predictions = json.loads((RV / f"{source}_thr03.json").read_text())
    label_rows = list(csv.DictReader((RV_DATA / "labels" / f"{source}_ball.csv").open(encoding="utf-8-sig")))
    labels = {int(row["Frame"]): [float(row["X"]), float(row["Y"])] if int(row["Visibility"]) else None
              for row in label_rows}
    assert len(predictions) == 249 and len(labels) == 50
    all_rows = extract(predictions, frames_from_video(RV_DATA / "videos" / f"{source}.mp4"), labels)
    assert len(all_rows) == 50
out = RV / f"motion_refinement_candidates_{source}.json"
out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
print(source, len(all_rows), out, flush=True)
