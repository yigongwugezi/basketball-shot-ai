"""Frozen decoder with exact prior JPG/median inputs on public BlurBall games."""

import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

import probe_balltrack_dark_decode as probe


SOURCE = Path(r"local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004/blurball")
ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/blurball_dark_cross_author")
OUTPUT = ROOT / "balltrack_dark_midpoint_jpg_parity.json"


def run_clip(infer, game):
    name = f"game{game}_001"
    frames = sorted((SOURCE / f"{name}_frames").glob("*.jpg"))
    assert len(frames) in (702, 69)
    with (ROOT / "labels" / f"{name}_ball.csv").open(newline="", encoding="utf-8") as handle:
        labels = {int(row["Frame"]): row for row in csv.DictReader(handle)}
    with (SOURCE / f"{name}_balltrack_aligned.csv").open(newline="", encoding="utf-8") as handle:
        prior = {int(row["Frame"]): row for row in csv.DictReader(handle)}
    assert set(labels) <= set(prior)
    raw = cv2.imread(str(frames[0]))
    sx, sy = raw.shape[1] / infer.width, raw.shape[0] / infer.height
    median = np.load(SOURCE / f"{name}_median100.npz")["median"]
    median = cv2.resize(median, (infer.width, infer.height)) / 255.0
    median = np.moveaxis(median[None], -1, 1)

    @lru_cache(maxsize=8)
    def frame(i):
        image = cv2.imread(str(frames[i]))
        assert image is not None
        return cv2.resize(image, (infer.width, infer.height)).astype(np.float32) / 255.0

    rows = {key: [] for key in ("official", "weighted", "dark")}
    details = []
    for fid in sorted(labels):
        seq = np.stack([frame(i) for i in range(fid - 3, fid + 1)])
        tensor = np.concatenate([median, np.moveaxis(seq, -1, 1)], 0).reshape(-1, infer.height, infer.width)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            pred, _, _ = infer.model.forward(frames=torch.from_numpy(tensor).unsqueeze(0).float().to(infer.device))
        hm = pred[0, 0].detach().cpu().numpy()
        rect = infer._predict_location(hm)
        x, y, w, h, _ = rect
        points = {"official": None if not w or not h else (int((x + w / 2) * sx), int((y + h / 2) * sy)),
                  "weighted": probe.weighted_point(hm, rect, sx, sy),
                  "dark": probe.dark_point(hm, rect, sx, sy)}
        old = prior[fid]
        reference = (int(old["X"]), int(old["Y"])) if int(old["Visibility"]) else None
        assert points["official"] == reference, (name, fid, points["official"], reference)
        for key, point in points.items():
            rows[key].append((labels[fid], point))
        details.append({"frame": fid, "gt": [int(labels[fid]["Visibility"]), float(labels[fid]["X"]), float(labels[fid]["Y"])],
                        **points})
    scores = {key: {"strict_4px": probe.score_at(value, 4), "diagnostic_8px": probe.score_at(value, 8)}
              for key, value in rows.items()}
    return {"frames": len(frames), "scored_frames": len(labels), "official_parity": True,
            "scores": scores, "details": details}


def main():
    prior = probe.base.prior
    infer = prior.BallInferencer(str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"),
                                str(prior.WEIGHT), device="cuda", thre=0.5, batchsize=1)
    report = {"protocol": "Exact existing JPG frames and saved high-resolution median; official published point parity required per scored frame; frozen DARK", "games": {}}
    for game in (22, 23):
        report["games"][str(game)] = run_clip(infer, game)
        print(game, {key: report["games"][str(game)]["scores"][key]["strict_4px"]["f1"]
                     for key in ("official", "weighted", "dark")}, flush=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
