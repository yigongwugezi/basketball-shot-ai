"""Frozen two-sided frame-difference refinement on public development matches."""

import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from probe_rgb_motion_refine import ROOT, read, score


SOURCE = ROOT / "rgb_motion_refine_train.json"
OUTPUT = ROOT / "rgb_bidirectional_refine_train.json"


def refine(prev, current, following, point):
    if point is None:
        return None
    cx, cy = point
    x0, x1 = max(0, cx - 10), min(current.shape[1], cx + 11)
    y0, y1 = max(0, cy - 10), min(current.shape[0], cy + 11)
    crop = np.s_[y0:y1, x0:x1]
    before, now, after = [cv2.cvtColor(frame[crop], cv2.COLOR_BGR2GRAY).astype(np.float32)
                          for frame in (prev, current, following)]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    weight = np.maximum(now - (before + after) / 2 - 16, 0) * (now / 255)
    weight *= np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 50)
    mass = float(weight.sum())
    if mass <= 0:
        return point
    dx = float((weight * (xx - cx)).sum() / mass)
    dy = float((weight * (yy - cy)).sum() / mass)
    length = np.hypot(dx, dy)
    if length > 3:
        dx, dy = dx * 3 / length, dy * 3 / length
    return round(cx + dx), round(cy + dy)


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    report = {"protocol": "Frozen bidirectional positive grayscale difference minus 16, 21x21, brightness, Gaussian sigma5, max3px from DARK; ten public train development matches", "clips": {}}
    for name, clip in source["clips"].items():
        cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
        assert cap.isOpened(), name
        rows = []
        try:
            for row in clip["details"]:
                fid = row["frame"]
                point = refine(read(cap, fid - 1), read(cap, fid), read(cap, fid + 1), row["dark"]) if row["dark"] is not None else None
                rows.append({"frame": fid, "gt": row["gt"], "dark": row["dark"], "rgb_motion": point})
        finally:
            cap.release()
        scores = {key: score(rows, tolerance) for key, tolerance in (("strict_4px", 4), ("diagnostic_8px", 8))}
        report["clips"][name] = {"scores": scores, "baseline_dark": clip["baseline_dark"], "details": rows}
        print(name, clip["baseline_dark"]["strict_4px"]["f1"], scores["strict_4px"]["f1"], flush=True)
    report["macro"] = {key: mean(c["scores"][key]["f1"] for c in report["clips"].values()) for key in ("strict_4px", "diagnostic_8px")}
    report["baseline_macro"] = {key: mean(c["baseline_dark"][key]["f1"] for c in report["clips"].values()) for key in ("strict_4px", "diagnostic_8px")}
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["baseline_macro"], report["macro"], OUTPUT)


if __name__ == "__main__":
    main()
