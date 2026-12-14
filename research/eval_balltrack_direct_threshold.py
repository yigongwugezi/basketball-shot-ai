"""Choose a BallTrack blob threshold on public train clips and freeze it."""

import csv
import glob
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from research import probe_balltrack_heatmap_top5_oracle as prior


TRAIN_ROOT = Path("local/workspace/research_tmp/racketvision_train_probe")
OUT = TRAIN_ROOT / "balltrack_direct_threshold.json"
TRAIN = ("match2_000", "match3_000")
CHECK = ("match4_000", "match144_000", "match151_000", "match153_000", "match154_000", "match173_000")
THRESHOLDS = (0.05, 0.1, 0.3, 0.5)


def paths_for(clip):
    if clip in TRAIN or clip == "match4_000":
        number = clip.split("_")[0]
        frames = sorted(glob.glob(str(TRAIN_ROOT / "balltrack/frames" / clip / "*.jpg")))
        labels = TRAIN_ROOT / "badminton/all" / number / "csv/000_ball.csv"
        median = TRAIN_ROOT / "balltrack" / f"{clip}_median100.npz"
        cached = TRAIN_ROOT / "balltrack" / f"{clip}_balltrack_aligned.csv"
    else:
        frames = sorted(glob.glob(str(prior.FRAMES / clip / "*.png")))
        if not frames:
            frames = sorted(glob.glob(str(prior.BASE / "frames" / clip / "*.jpg")))
        labels = prior.LABELS / f"{clip}_ball.csv"
        median = prior.BASE / f"{clip}_median100.npz"
        cached = prior.BASE / f"{clip}_balltrack_aligned.csv"
    assert len(frames) in (249, 250)
    return frames, labels, median, cached


def score(rows):
    counts = {k: 0 for k in ("tp", "tn", "fp1", "fp2", "fn")}
    for gt, point in rows:
        if not int(gt["Visibility"]):
            kind = "tn" if point is None else "fp2"
        elif point is None:
            kind = "fn"
        else:
            kind = "tp" if math.dist(point, (float(gt["X"]), float(gt["Y"]))) < 4 else "fp1"
        counts[kind] += 1
    tp = counts["tp"]
    return {"counts": counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def main():
    infer = prior.BallInferencer(str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"), str(prior.WEIGHT), device="cuda", thre=0.5, batchsize=1)
    report = {"protocol": "Public RacketVision train match2/3 equal-match mean F1 selects one of .05/.1/.3/.5 (tie higher); frozen to train match4 and five val matches; same heatmap, official blob decoder, original <4px, 50 human frames/clip", "clips": {}}
    for clip in TRAIN + CHECK:
        paths, label_file, median_file, csv_file = paths_for(clip)
        labels = {int(r["Frame"]): r for r in csv.DictReader(label_file.open(newline=""))}
        cached = {int(r["Frame"]): r for r in csv.DictReader(csv_file.open(newline=""))}
        assert len(labels) == 50 and set(labels) <= set(cached)
        image = cv2.imread(paths[0])
        sy, sx = image.shape[0] / infer.height, image.shape[1] / infer.width
        median = np.load(median_file)["median"]
        median = cv2.resize(median, (infer.width, infer.height)) / 255.0
        median = np.moveaxis(np.expand_dims(median, 0), -1, 1)

        @lru_cache(maxsize=8)
        def frame(i):
            return cv2.resize(cv2.imread(paths[i]), (infer.width, infer.height)).astype(np.float32) / 255.0

        rows = {str(t): [] for t in THRESHOLDS}
        for f in sorted(labels):
            seq = np.stack([frame(j) for j in range(f - 3, f + 1)])
            data = np.concatenate([median, np.moveaxis(seq, -1, 1)], 0).reshape(-1, infer.height, infer.width)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                pred, _, _ = infer.model.forward(frames=torch.from_numpy(data).unsqueeze(0).float().to(infer.device))
            hm = pred[0, 0].detach().cpu().numpy()
            for t in THRESHOLDS:
                infer.thre = t
                x, y, w, h, _ = infer._predict_location(hm)
                point = None if (w == 0 or h == 0) else (int((x + w / 2) * sx), int((y + h / 2) * sy))
                if t == 0.5:
                    old = cached[f]
                    assert (point is None) == (not bool(int(old["Visibility"])))
                    assert (point or (0, 0)) == (int(old["X"]), int(old["Y"])), (clip, f, point, old)
                rows[str(t)].append((labels[f], point))
        report["clips"][clip] = {t: score(rows[t]) for t in rows}
        print(clip, {t: round(report["clips"][clip][str(t)]["f1"] * 100, 3) for t in THRESHOLDS}, flush=True)
    chosen = max(THRESHOLDS, key=lambda t: (sum(report["clips"][clip][str(t)]["f1"] for clip in TRAIN) / len(TRAIN), t))
    report["selected_threshold"] = chosen
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("selected", chosen, OUT, flush=True)


if __name__ == "__main__":
    main()
