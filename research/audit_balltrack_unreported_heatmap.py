"""Read-only heatmap audit for six visible public frames with no BallTrack point."""

import csv
import glob
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from research import probe_balltrack_heatmap_top5_oracle as prior


CLIP = "match151_000"
FRAMES = (13, 27, 32, 60, 206, 215)
OUT = Path("local/workspace/research_tmp/balltrack_unreported_heatmap.json")


def main():
    paths = sorted(glob.glob(str(prior.FRAMES / CLIP / "*.png")))
    assert len(paths) in (249, 250)
    gt = {int(r["Frame"]): r for r in csv.DictReader((prior.LABELS / f"{CLIP}_ball.csv").open(newline=""))}
    cached = {int(r["Frame"]): r for r in csv.DictReader((prior.BASE / f"{CLIP}_balltrack_aligned.csv").open(newline=""))}
    infer = prior.BallInferencer(str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"), str(prior.WEIGHT), device="cuda", thre=0.5, batchsize=1)
    image = cv2.imread(paths[0])
    sy, sx = image.shape[0] / infer.height, image.shape[1] / infer.width
    median = np.load(prior.BASE / f"{CLIP}_median100.npz")["median"]
    median = cv2.resize(median, (infer.width, infer.height)) / 255.0
    median = np.moveaxis(np.expand_dims(median, 0), -1, 1)

    @lru_cache(maxsize=8)
    def frame(i):
        return cv2.resize(cv2.imread(paths[i]), (infer.width, infer.height)).astype(np.float32) / 255.0

    rows = {}
    for f in FRAMES:
        label = gt[f]
        assert int(label["Visibility"]) == 1 and int(cached[f]["Visibility"]) == 0
        seq = np.stack([frame(j) for j in range(f - 3, f + 1)])
        data = np.concatenate([deepcopy(median), np.moveaxis(seq, -1, 1)], 0).reshape(-1, infer.height, infer.width)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            pred, _, _ = infer.model.forward(frames=torch.from_numpy(data).unsqueeze(0).float().to(infer.device))
        hm = pred[0, 0].detach().cpu().numpy()
        x, y, w, h, _ = infer._predict_location(hm)
        assert (int((x + w / 2) * sx), int((y + h / 2) * sy)) == (0, 0)
        gx = min(max(round(float(label["X"]) / sx - 0.5), 0), infer.width - 1)
        gy = min(max(round(float(label["Y"]) / sy - 0.5), 0), infer.height - 1)
        local = float(hm[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2].max())
        peak = float(hm.max())
        rows[str(f)] = {"gt_xy": [int(label["X"]), int(label["Y"])], "heatmap_cell": [gx, gy], "local_radius1_max": local, "global_max": peak, "local_to_global": local / peak if peak else None, "local_above_official_threshold": local >= 0.5}
        print(f, round(local, 4), round(peak, 4), flush=True)
    OUT.write_text(json.dumps({"protocol": "Six visible match151 frames with official (0,0); same weight/4-frame input/median; GT only to sample 3x3 local heatmap, no tuning", "frames": rows}, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
