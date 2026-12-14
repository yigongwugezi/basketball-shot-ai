"""Describe GT residual versus predicted velocity by public match, without model selection."""

import csv
import json
from math import dist
from pathlib import Path

import numpy as np


DATA = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets")
EXPERIMENT = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
DEV = Path("local/research/WASB_BADMINTON_DEV_20261003")
RV = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
RV_LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_lengths(folder):
    return [len(list(csv.DictReader(p.open(encoding="utf-8-sig")))) // 3 * 3
            for p in sorted(folder.glob("*.csv"))]


def slices(rows, lengths):
    assert sum(lengths) == len(rows), (sum(lengths), len(rows))
    start = 0
    for length in lengths:
        yield rows[start:start + length]
        start += length


def estimate(clips, labels=None):
    velocities, residuals = [], []
    for clip_i, clip in enumerate(clips):
        targets = labels[clip_i] if labels is not None else None
        for t in range(1, len(clip) - 1):
            prev, cur, nxt = (clip[t + j]["pred_xy"] for j in (-1, 0, 1))
            gt = (targets.get(t) if targets is not None else clip[t]["gt_xy"])
            if prev is None or cur is None or nxt is None or gt is None:
                continue
            if dist(gt, cur) >= 10:
                continue
            velocities.append(((nxt[0] - prev[0]) / 2, (nxt[1] - prev[1]) / 2))
            residuals.append((gt[0] - cur[0], gt[1] - cur[1]))
    n = len(velocities)
    if n < 5:
        return {"n": n, "fit": None}
    v, r = np.asarray(velocities), np.asarray(residuals)
    design = np.zeros((2 * n, 3))
    design[:n, 0], design[n:, 1] = 1, 1
    design[:n, 2], design[n:, 2] = v[:, 0], v[:, 1]
    bx, by, alpha = np.linalg.lstsq(design, np.r_[r[:, 0], r[:, 1]], rcond=None)[0]
    return {"n": n, "intercept_xy_px": [float(bx), float(by)], "alpha": float(alpha),
            "mean_speed_px_per_frame": float(np.linalg.norm(v, axis=1).mean())}


result = {"protocol": "Descriptive only; visible GT and p[t-1:t+1] present, uncorrected p[t] error <10 original-image px; centered predicted velocity; one shared alpha with separate x/y intercepts. Clip boundaries respected. GT only diagnoses residuals, not an executable method. Source/match, not frame, is unit.", "units": {}}
for match in (7, 10):
    rows = load(DEV / f"match{match}_full_thr03_predictions.json")
    lengths = csv_lengths(DEV / "datasets/badminton" / f"match{match}" / "csv")
    result["units"][f"badminton_train_match{match}"] = estimate(list(slices(rows, lengths)))

rows = load(EXPERIMENT / "badminton_full_thr03_predictions.json")
lengths = []
for match in (1, 2, 3):
    current = csv_lengths(DATA / "badminton" / f"test_match{match}" / "csv")
    lengths.extend(current)
    result["units"][f"badminton_test_match{match}"] = estimate(list(slices(rows[:sum(current)], current)))
    rows = rows[sum(current):]
assert not rows and sum(lengths) == 12627

rows = load(EXPERIMENT / "tennis_full_step3/heatmap_probe_thr03_with_predictions.json")
for game in (8, 9, 10):
    lengths = [len(list(clip.glob("*.jpg"))) // 3 * 3
               for clip in sorted((DATA / "tennis" / f"game{game}").iterdir()) if clip.is_dir()]
    count = sum(lengths)
    result["units"][f"tennis_game{game}"] = estimate(list(slices(rows[:count], lengths)))
    rows = rows[count:]
assert not rows

rows = load(EXPERIMENT / "soccer_full_thr05_predictions.json")
for source in ("ID-5", "ID-6"):
    count = len(list((DATA / "soccer/frames" / source).glob("*.png"))) // 3 * 3
    result["units"][f"soccer_{source}"] = estimate([rows[:count]])
    rows = rows[count:]
assert not rows

for match in (140, 141, 142, 143, 144, 145, 151, 153, 154, 173):
    clip = f"match{match}_000"
    rows = load(RV / f"{clip}_thr03.json")
    label_rows = list(csv.DictReader((RV_LABELS / f"{clip}_ball.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 249 and len(label_rows) == 50
    labels = {int(row["Frame"]): (float(row["X"]), float(row["Y"]))
              for row in label_rows if int(row["Visibility"])}
    assert all(0 <= t < 249 for t in labels)
    result["units"][f"racketvision_{clip}"] = estimate([rows], [labels])

out = RV / "wasb_velocity_phase_audit.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
for name, value in result["units"].items():
    print(name, value)
