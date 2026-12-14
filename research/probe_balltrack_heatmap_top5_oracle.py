"""Audit candidate existence in RacketVision's released BallTrack heatmaps."""

import csv
import glob
import json
import sys
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch


SOURCE = Path("local/data/public_data/tools/racketvision_code_c44af2a_20260924/RacketVision-c44af2a08524d3cb54d818f19686f4cdea4d2793/source")
WEIGHT = Path("local/data/public_data/downloads/racketvision_official_models_20260924/checkpoints/balltrack_best.pth")
FRAMES = Path("local/data/experiments/RACKETVISION_WASB_PUBLIC_VAL_20261004/rv_val_badminton/frame")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
BASE = Path("local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004")
OUT = Path("local/workspace/research_tmp/balltrack_top5_oracle.json")
CLIPS = ("match144_000", "match151_000", "match153_000", "match154_000", "match173_000")

sys.path.insert(0, str(SOURCE / "BallTrack"))
from inference import BallInferencer  # noqa: E402


def peaks(hm, sx, sy):
    values = hm.copy()
    out = []
    for _ in range(5):
        y, x = np.unravel_index(values.argmax(), values.shape)
        out.append({"xy": [int((x + 0.5) * sx), int((y + 0.5) * sy)], "score": float(hm[y, x])})
        values[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = -np.inf
    return out


def main():
    infer = BallInferencer(str(SOURCE / "BallTrack/configs/tracknetv3_base.py"), str(WEIGHT), device="cuda", thre=0.5, batchsize=1)
    report = {"protocol": "Five public RacketVision val clips, 50 human frames each; fixed official BallTrack model/median/0.5 decoder, 4-frame training target alignment; top five heatmap peaks, 4 heatmap px suppression, no score threshold; GT only for <4 original-px oracle; match unit", "clips": {}}
    for clip in CLIPS:
        paths = sorted(glob.glob(str(FRAMES / clip / "*.png")))
        if not paths:
            paths = sorted(glob.glob(str(BASE / "frames" / clip / "*.jpg")))
        labels = {int(r["Frame"]): r for r in csv.DictReader((LABELS / f"{clip}_ball.csv").open(newline=""))}
        cached = {int(r["Frame"]): r for r in csv.DictReader((BASE / f"{clip}_balltrack_aligned.csv").open(newline=""))}
        assert len(paths) in (249, 250) and len(labels) == 50 and set(labels) <= set(cached)
        image = cv2.imread(paths[0])
        ih, iw = image.shape[:2]
        sx, sy = iw / infer.width, ih / infer.height
        median = np.load(BASE / f"{clip}_median100.npz")["median"]
        median = cv2.resize(median, (infer.width, infer.height)) / 255.0
        median = np.moveaxis(np.expand_dims(median, 0), -1, 1)

        @lru_cache(maxsize=8)
        def frame(i):
            return cv2.resize(cv2.imread(paths[i]), (infer.width, infer.height)).astype(np.float32) / 255.0

        rows = {}
        for f in sorted(labels):
            assert f >= 3
            seq = np.stack([frame(j) for j in range(f - 3, f + 1)])
            data = np.concatenate([deepcopy(median), np.moveaxis(seq, -1, 1)], 0).reshape(-1, infer.height, infer.width)
            data = torch.from_numpy(data).unsqueeze(0).float().to(infer.device)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                pred, _, _ = infer.model.forward(frames=data)
            hm = pred[0, 0].detach().cpu().numpy()
            x, y, w, h, _ = infer._predict_location(hm)
            original = (int((x + w / 2) * sx), int((y + h / 2) * sy))
            old = cached[f]
            assert original == (int(old["X"]), int(old["Y"])), (clip, f, original, old["X"], old["Y"])
            candidates = peaks(hm, sx, sy)
            gt = labels[f]
            if int(gt["Visibility"]):
                xy = (float(gt["X"]), float(gt["Y"]))
                base_ok = bool(np.hypot(original[0] - xy[0], original[1] - xy[1]) < 4)
                top5_ok = any(np.hypot(p["xy"][0] - xy[0], p["xy"][1] - xy[1]) < 4 for p in candidates)
            else:
                base_ok = top5_ok = None
            rows[str(f)] = {"official_xy": original, "peaks": candidates, "gt_visible": bool(int(gt["Visibility"])), "official_correct": base_ok, "top5_oracle_correct": top5_ok}
        miss = [row for row in rows.values() if row["gt_visible"] and not row["official_correct"]]
        rescue = sum(row["top5_oracle_correct"] for row in miss)
        report["clips"][clip] = {"labels": len(labels), "visible_official_miss": len(miss), "top5_oracle_rescue": rescue, "frames": rows}
        print(clip, len(miss), rescue, flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
