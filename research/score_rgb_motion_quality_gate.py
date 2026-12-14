"""Select a compact-motion quality gate on the ten original public training matches."""

import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from probe_rgb_motion_refine import ROOT, read, score


SOURCE = ROOT / "rgb_motion_refine_train.json"
OUTPUT = ROOT / "rgb_motion_quality_gate_train.json"
THRESHOLDS = (None, 0.8, 0.7, 0.6, 0.5)


def concentration(prev, current, dark, candidate):
    cx, cy = dark
    x0, x1 = max(0, cx - 10), min(current.shape[1], cx + 11)
    y0, y1 = max(0, cy - 10), min(current.shape[0], cy + 11)
    before = cv2.cvtColor(prev[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    now = cv2.cvtColor(current[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    energy = np.maximum(now - before - 16, 0) * (now / 255)
    total = float(energy.sum())
    return 0.0 if total <= 0 else float(energy[(xx - candidate[0]) ** 2 + (yy - candidate[1]) ** 2 <= 16].sum() / total)


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    report = {"protocol": "V1 candidate fixed; raw positive difference x current brightness concentration within 4px of candidate / full 21x21; select on ten train match macro F1; tie prefers DARK then stricter gate", "clips": {}}
    for name, clip in source["clips"].items():
        cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
        assert cap.isOpened(), name
        rows = []
        try:
            for row in clip["details"]:
                quality = (concentration(read(cap, row["frame"] - 1), read(cap, row["frame"]), row["dark"], row["rgb_motion"])
                           if row["dark"] is not None and row["rgb_motion"] != row["dark"] else None)
                rows.append({**row, "quality": quality})
        finally:
            cap.release()
        scores = {}
        for threshold in THRESHOLDS:
            gated = [{**row, "rgb_motion": row["rgb_motion"] if threshold is not None and row["quality"] is not None and row["quality"] >= threshold else row["dark"]}
                     for row in rows]
            scores[str(threshold)] = {"strict_4px": score(gated, 4), "diagnostic_8px": score(gated, 8),
                                      "changed_points": sum(x["rgb_motion"] != x["dark"] for x in gated)}
        report["clips"][name] = {"scores": scores, "details": rows}
        print(name, {key: round(value["strict_4px"]["f1"], 4) for key, value in scores.items()}, flush=True)
    report["macro_4px"] = {str(t): mean(c["scores"][str(t)]["strict_4px"]["f1"] for c in report["clips"].values()) for t in THRESHOLDS}
    best = str(THRESHOLDS[0])
    for t in THRESHOLDS[1:]:
        if report["macro_4px"][str(t)] > report["macro_4px"][best] + 1e-12:
            best = str(t)
    report["selected"] = best
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["macro_4px"], "selected", best, OUTPUT)


if __name__ == "__main__":
    main()
