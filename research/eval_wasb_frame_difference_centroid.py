"""Frozen, label-free three-frame image-difference centroid baseline for WASB."""

import csv
import json
import sys
from collections import Counter
from math import dist
from pathlib import Path

import cv2
import numpy as np


DEV = Path("local/research/WASB_BADMINTON_DEV_20261003")
RV = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
RV_DATA = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton")
SHIFT = (1.5, 1.0)


def corrected(pred, prev, cur, nxt):
    if pred is None or prev is None or nxt is None:
        return pred
    h, w = cur.shape
    radius = round(8 * w / 1280)
    limit = 4 * w / 1280
    x, y = pred
    x0, x1 = max(0, round(x) - radius), min(w, round(x) + radius + 1)
    y0, y1 = max(0, round(y) - radius), min(h, round(y) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return pred
    a = cur[y0:y1, x0:x1].astype(np.float32)
    b = prev[y0:y1, x0:x1].astype(np.float32)
    c = nxt[y0:y1, x0:x1].astype(np.float32)
    response = np.abs(a - (b + c) / 2)
    cutoff = np.percentile(response, 75)
    weights = np.where(response >= cutoff, response, 0)
    total = weights.sum()
    if total <= 0:
        return pred
    yy, xx = np.mgrid[y0:y1, x0:x1]
    point = (float((weights * xx).sum() / total), float((weights * yy).sum() / total))
    return point if dist(point, pred) <= limit else pred


def score(pairs):
    counts = Counter()
    for gt, pred in pairs:
        if gt is None:
            counts["fp2" if pred is not None else "tn"] += 1
        elif pred is None:
            counts["fn"] += 1
        else:
            counts["tp" if dist(gt, pred) < 4 else "fp1"] += 1
    tp = counts["tp"]
    denominator = 2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"]
    return {**dict(counts), "f1": 2 * tp / denominator if denominator else 0}


def frames_from_paths(paths):
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        assert gray is not None, path
        yield gray


def frames_from_video(path):
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), path
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()


def process_clip(predictions, frames, sparse_gt=None):
    originals, shifted, refined = [], [], []
    iterator = iter(frames)
    prev = None
    cur = next(iterator)
    nxt = next(iterator, None)
    for t, row in enumerate(predictions):
        assert cur is not None and (cur.shape == nxt.shape if nxt is not None else True)
        pred = row["pred_xy"]
        gt = sparse_gt.get(t, "skip") if sparse_gt is not None else row["gt_xy"]
        if gt != "skip":
            originals.append((gt, pred))
            shifted.append((gt, (pred[0] + SHIFT[0], pred[1] + SHIFT[1]) if pred is not None else None))
            refined.append((gt, corrected(pred, prev, cur, nxt if t + 1 < len(predictions) else None)))
        prev, cur = cur, nxt
        nxt = next(iterator, None)
    # WASB Step=3 drops a final 1–2 video frames, which are outside its prediction rows.
    if hasattr(iterator, "close"):
        iterator.close()
    return originals, shifted, refined


def report(sets):
    result = {}
    for name, pairs in zip(("direct_03", "fixed_shift_03", "frame_difference_centroid_03"), sets):
        result[name] = score(pairs)
    result["evaluated_labels"] = len(sets[0])
    return result


if __name__ == "__main__":
    target = sys.argv[1]
    all_sets = [[], [], []]
    units = {}
    if target in ("match7", "match10"):
        rows = json.loads((DEV / f"{target}_full_thr03_predictions.json").read_text())
        start = 0
        for csv_path in sorted((DEV / "datasets/badminton" / target / "csv").glob("*.csv")):
            n = len(list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))) // 3 * 3
            paths = sorted((csv_path.parent.parent / "frame" / csv_path.stem.removesuffix("_ball")).glob("*.png"))
            assert len(paths) >= n
            sets = process_clip(rows[start:start + n], frames_from_paths(paths[:n]))
            for all_pairs, pairs in zip(all_sets, sets):
                all_pairs.extend(pairs)
            start += n
        assert start == len(rows)
        units[target] = report(all_sets)
    elif target == "racketvision":
        for match in (140, 141, 142, 143, 144, 145, 151, 153, 154, 173):
            clip = f"match{match}_000"
            rows = json.loads((RV / f"{clip}_thr03.json").read_text())
            labels = list(csv.DictReader((RV_DATA / "labels" / f"{clip}_ball.csv").open(encoding="utf-8-sig")))
            gt = {int(row["Frame"]): (float(row["X"]), float(row["Y"])) if int(row["Visibility"]) else None
                  for row in labels}
            assert len(rows) == 249 and len(gt) == 50
            sets = process_clip(rows, frames_from_video(RV_DATA / "videos" / f"{clip}.mp4"), gt)
            units[clip] = report(sets)
            for all_pairs, pairs in zip(all_sets, sets):
                all_pairs.extend(pairs)
            print(clip, units[clip], flush=True)
        units["pooled"] = report(all_sets)
    else:
        raise ValueError(target)
    out = RV / f"frame_difference_centroid_{target}.json"
    out.write_text(json.dumps({"protocol": "Fixed, label-free three-frame abs difference top-quartile weighted centroid in radius 8px @1280 width, max move 4px @1280 width; no visibility changes; clip boundaries; original-image <4px F1. Exploratory already-seen sources, not a novel method.", "units": units}, indent=2), encoding="utf-8")
    print(out, units.get("pooled", units.get(target)), flush=True)
