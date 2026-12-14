"""Evaluate the development-selected motion gate once on five new public train matches."""

import json
from pathlib import Path
from statistics import mean

import cv2

from probe_rgb_motion_refine import ROOT, read, score
from score_rgb_motion_quality_gate import concentration


DEVELOPMENT = ROOT / "rgb_motion_quality_gate_train.json"
SOURCE = ROOT / "rgb_motion_refine_new_holdout.json"
OUTPUT = ROOT / "rgb_motion_quality_gate_new_holdout.json"


def main():
    selected = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))["selected"]
    assert selected == "0.5"
    threshold = float(selected)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    report = {"frozen_threshold": threshold, "source": str(SOURCE), "clips": {}}
    for name, clip in source["clips"].items():
        cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
        assert cap.isOpened()
        rows = []
        try:
            for row in clip["details"]:
                quality = (concentration(read(cap, row["frame"] - 1), read(cap, row["frame"]), row["dark"], row["rgb_motion"])
                           if row["dark"] is not None and row["rgb_motion"] != row["dark"] else None)
                chosen = row["rgb_motion"] if quality is not None and quality >= threshold else row["dark"]
                rows.append({**row, "candidate": row["rgb_motion"], "rgb_motion": chosen, "quality": quality})
        finally:
            cap.release()
        scores = {"strict_4px": score(rows, 4), "diagnostic_8px": score(rows, 8)}
        report["clips"][name] = {"scores": scores, "baseline_dark": clip["baseline_dark"], "details": rows}
        print(name, clip["baseline_dark"]["strict_4px"]["f1"], scores["strict_4px"]["f1"], flush=True)
    report["macro"] = {key: mean(c["scores"][key]["f1"] for c in report["clips"].values()) for key in ("strict_4px", "diagnostic_8px")}
    report["baseline_macro"] = {key: mean(c["baseline_dark"][key]["f1"] for c in report["clips"].values()) for key in ("strict_4px", "diagnostic_8px")}
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["baseline_macro"], report["macro"], OUTPUT)


if __name__ == "__main__":
    main()
