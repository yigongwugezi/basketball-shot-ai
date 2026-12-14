"""Frozen local RGB motion refinement of DARK points on public train matches."""

import json
import math
from pathlib import Path
from statistics import mean

import cv2
import numpy as np


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
INPUTS = ("balltrack_dark_decode.json", "balltrack_dark_decode_extra.json")
OUTPUT = ROOT / "rgb_motion_refine_train.json"


def read(cap, index):
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == index + 1, index
    return frame


def refine(prev, current, point):
    if point is None:
        return None
    cx, cy = point
    x0, x1 = max(0, cx - 10), min(current.shape[1], cx + 11)
    y0, y1 = max(0, cy - 10), min(current.shape[0], cy + 11)
    before = cv2.cvtColor(prev[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    now = cv2.cvtColor(current[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    weight = np.maximum(now - before - 16, 0) * (now / 255) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 50)
    mass = float(weight.sum())
    if mass <= 0:
        return point
    dx, dy = float((weight * (xx - cx)).sum() / mass), float((weight * (yy - cy)).sum() / mass)
    length = math.hypot(dx, dy)
    if length > 3:
        dx, dy = dx * 3 / length, dy * 3 / length
    return round(cx + dx), round(cy + dy)


def score(rows, tolerance):
    counts = dict.fromkeys(("tp", "tn", "fp1", "fp2", "fn"), 0)
    for row in rows:
        gt, point = row["gt"], row["rgb_motion"]
        if not gt[0]:
            category = "tn" if point is None else "fp2"
        elif point is None:
            category = "fn"
        else:
            category = "tp" if math.dist(point, gt[1:]) < tolerance else "fp1"
        counts[category] += 1
    tp = counts["tp"]
    return {"counts": counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def main():
    report = {"protocol": "Frozen positive grayscale frame difference minus 16 in 21x21 RGB window, current intensity, Gaussian sigma5, max3px shift from DARK; train prefixes only", "clips": {}}
    for filename in INPUTS:
        source = json.loads((ROOT / filename).read_text(encoding="utf-8"))
        for name, clip in source["clips"].items():
            assert name not in report["clips"]
            cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
            assert cap.isOpened(), name
            rows = []
            try:
                for detail in clip["details"]:
                    fid = detail["frame"]
                    point = refine(read(cap, fid - 1), read(cap, fid), detail["dark"]) if detail["dark"] is not None else None
                    rows.append({"frame": fid, "gt": detail["gt"], "dark": detail["dark"], "rgb_motion": point})
            finally:
                cap.release()
            scores = {"strict_4px": score(rows, 4), "diagnostic_8px": score(rows, 8)}
            report["clips"][name] = {"source": filename, "scores": scores, "baseline_dark": clip["scores"]["dark"], "details": rows}
            print(name, clip["scores"]["dark"]["strict_4px"]["f1"], scores["strict_4px"]["f1"], flush=True)
    report["macro"] = {key: mean(clip["scores"][key]["f1"] for clip in report["clips"].values()) for key in ("strict_4px", "diagnostic_8px")}
    report["baseline_macro"] = {key: mean(clip["baseline_dark"][key]["f1"] for clip in report["clips"].values()) for key in ("strict_4px", "diagnostic_8px")}
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["baseline_macro"], report["macro"], OUTPUT)


if __name__ == "__main__":
    main()
