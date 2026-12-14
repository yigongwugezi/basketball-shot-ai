"""Compare two public ball predictions using fixed local three-frame motion contrast."""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.eval_balltrack_direct_threshold import score


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
DEV = ("match2_002", "match3_001", "match4_002", "match5_002", "match7_001")
HOLDOUT = "match8_002"
OUTPUT = ROOT / "balltrack_blurball_motion_choice.json"


def read_motion(cap, frame):
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
    images = []
    for _ in range(3):
        ok, image = cap.read()
        assert ok
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32))
    assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == frame + 2
    return np.abs(images[1] - (images[0] + images[2]) * 0.5)


def contrast(motion, point):
    x, y = map(round, point)
    h, w = motion.shape
    x0, x1 = max(0, x - 20), min(w, x + 21)
    y0, y1 = max(0, y - 20), min(h, y + 21)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    radius = (xx - x) ** 2 + (yy - y) ** 2
    patch = motion[y0:y1, x0:x1]
    inner, ring = patch[radius <= 25], patch[(radius >= 144) & (radius <= 400)]
    return float(inner.mean() - ring.mean()) if inner.size and ring.size else float("-inf")


def evaluate(names, source):
    clips, pooled = {}, []
    for name in names:
        cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
        assert cap.isOpened()
        rows, details, switches = [], [], 0
        try:
            for item in source["clips"][name]["details"]:
                row = {"Visibility": int(item["gt_visible"]), "X": item["gt"][0], "Y": item["gt"][1]}
                bt, bb = item["balltrack"], item["blurball"]
                chosen, bt_motion, bb_motion = bt, None, None
                if bt is not None and bb is not None and math.dist(bt, bb) >= 12:
                    motion = read_motion(cap, item["frame"])
                    bt_motion, bb_motion = contrast(motion, bt), contrast(motion, bb)
                    if bb_motion > bt_motion:
                        chosen = bb
                        switches += 1
                rows.append((row, chosen))
                details.append({"frame": item["frame"], "balltrack": bt, "blurball": bb,
                                "balltrack_motion": bt_motion, "blurball_motion": bb_motion,
                                "chosen": "blurball" if chosen is bb and bb is not None else "balltrack"})
        finally:
            cap.release()
        result = score(rows)
        assert score([(row, item["balltrack"]) for (row, _), item in zip(rows, source["clips"][name]["details"])]) == source["clips"][name]["balltrack"]
        clips[name] = {"score": result, "baseline": source["clips"][name]["balltrack"],
                       "switches": switches, "details": details}
        pooled.extend(rows)
    return {"clips": clips, "pooled": score(pooled)}


def main():
    source = json.loads((ROOT / "balltrack_blurball_train_oracle.json").read_text())
    report = {"rule": "3-frame grayscale motion inner radius 5 minus ring 12-20; choose larger if points >=12px apart",
              "dev": evaluate(DEV, source), "holdout": evaluate((HOLDOUT,), source)}
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for group in ("dev", "holdout"):
        print(group, report[group]["pooled"],
              {name: (v["baseline"]["f1"], v["score"]["f1"], v["switches"])
               for name, v in report[group]["clips"].items()})
    print(OUTPUT)


if __name__ == "__main__":
    main()
