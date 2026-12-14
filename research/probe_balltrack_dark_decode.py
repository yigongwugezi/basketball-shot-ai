"""Fixed DARK-style heatmap decoding baseline on six public training clips."""

import csv
import json
import math
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import eval_balltrack_direct_threshold as base
from research.eval_balltrack_weighted_blob_center import weighted_point


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
NAMES = ("match2_002", "match3_001", "match4_002", "match5_002", "match7_001", "match8_002")
OUTPUT = ROOT / "balltrack_dark_decode.json"
MEDIAN_MODE = "lowres"
MEDIAN_PATH = None


def dark_point(hm, rect, sx, sy):
    x, y, w, h, _ = rect
    if not w or not h:
        return None
    blurred = cv2.GaussianBlur(hm.astype(np.float32, copy=False), (3, 3), 0.8)
    iy, ix = np.unravel_index(np.argmax(blurred[y : y + h, x : x + w]), (h, w))
    px, py = x + int(ix), y + int(iy)
    offset = np.zeros(2, dtype=np.float64)
    if 1 <= px < hm.shape[1] - 1 and 1 <= py < hm.shape[0] - 1:
        log = np.log(np.maximum(blurred[py - 1 : py + 2, px - 1 : px + 2], 1e-10))
        dx, dy = (log[1, 2] - log[1, 0]) / 2, (log[2, 1] - log[0, 1]) / 2
        dxx = log[1, 2] - 2 * log[1, 1] + log[1, 0]
        dyy = log[2, 1] - 2 * log[1, 1] + log[0, 1]
        dxy = (log[2, 2] - log[2, 0] - log[0, 2] + log[0, 0]) / 4
        hessian = np.array([[dxx, dxy], [dxy, dyy]], dtype=np.float64)
        if np.isfinite(hessian).all() and abs(np.linalg.det(hessian)) > 1e-8:
            offset = np.clip(-np.linalg.solve(hessian, [dx, dy]), -1, 1)
    return int((px + offset[0] + 0.5) * sx), int((py + offset[1] + 0.5) * sy)


def blob_shape(hm, rect):
    x, y, w, h, _ = rect
    if not w or not h:
        return None
    crop = hm[y : y + h, x : x + w].astype(np.float32)
    weight = np.where(crop > 0.5, crop, 0.0)
    mass = float(weight.sum())
    assert mass > 0
    yy, xx = np.indices(crop.shape)
    mx, my = float((xx * weight).sum() / mass), float((yy * weight).sum() / mass)
    xx, yy = xx - mx, yy - my
    cov = np.array([[(weight * xx * xx).sum(), (weight * xx * yy).sum()],
                    [(weight * xx * yy).sum(), (weight * yy * yy).sum()]]) / mass
    small, large = np.linalg.eigvalsh(cov)
    return {"area": int(np.count_nonzero(weight)), "mass": mass,
            "ratio": float((large + 0.25) / (small + 0.25))}


def score_at(rows, tolerance):
    counts = {key: 0 for key in ("tp", "tn", "fp1", "fp2", "fn")}
    for gt, point in rows:
        if not int(gt["Visibility"]):
            kind = "tn" if point is None else "fp2"
        elif point is None:
            kind = "fn"
        else:
            kind = "tp" if math.dist(point, (float(gt["X"]), float(gt["Y"]))) < tolerance else "fp1"
        counts[kind] += 1
    tp = counts["tp"]
    return {"counts": counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def run_clip(infer, name, saved):
    cap = cv2.VideoCapture(str(ROOT / "videos" / f"{name}.mp4"))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sx, sy = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / infer.width, cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / infer.height

    def read_raw(i):
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, image = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(i) + 1:
            # Some MP4s decode their last frame sequentially but cannot seek to it.
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(int(i) + 1):
                ok, image = cap.read()
                assert ok
            assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == int(i) + 1
        return image

    def read(i):
        return cv2.resize(read_raw(i), (infer.width, infer.height)).astype(np.float32) / 255.0

    try:
        indices = np.linspace(0, n - 1, 100, dtype=int)
        scratch = None
        if MEDIAN_MODE == "provided":
            assert MEDIAN_PATH is not None
            raw_median = np.load(MEDIAN_PATH)["median"]
            median = cv2.resize(raw_median, (infer.width, infer.height)).astype(np.float32) / 255.0
            median = np.moveaxis(median[None], -1, 1)
        elif MEDIAN_MODE == "fullres":
            with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".median.dat", delete=False) as tmp:
                scratch = Path(tmp.name)
            stack = np.memmap(scratch, dtype=np.uint8, mode="w+", shape=(100, int(sy * infer.height), int(sx * infer.width), 3))
            for j, i in enumerate(indices):
                stack[j] = read_raw(i)
        else:
            assert MEDIAN_MODE == "lowres"
            stack = np.stack([np.uint8(read(i) * 255) for i in indices])
        if MEDIAN_MODE != "provided":
            stack.partition((49, 50), axis=0)
            median = (stack[49].astype(np.float32) + stack[50]) * 0.5
            if MEDIAN_MODE == "fullres":
                median = cv2.resize(median.astype(np.uint8), (infer.width, infer.height)).astype(np.float32)
            median /= 255.0
            median = np.moveaxis(median[None], -1, 1)
            del stack
        if scratch is not None:
            scratch.unlink()

        @lru_cache(maxsize=8)
        def frame(i):
            return read(i)

        with (ROOT / "labels" / f"{name}_ball.csv").open(newline="") as f:
            labels = {int(row["Frame"]): row for row in csv.DictReader(f)}
        rows = {key: [] for key in ("official", "weighted", "dark")}
        details = []
        known = ({d["frame"]: d["balltrack"] for d in saved["clips"][name]["details"]}
                 if name in saved["clips"] else None)
        for fid in sorted(labels):
            sequence = np.stack([frame(i) for i in range(fid - 3, fid + 1)])
            tensor = np.concatenate([median, np.moveaxis(sequence, -1, 1)], 0).reshape(-1, infer.height, infer.width)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=infer.device.type == "cuda"):
                pred, _, _ = infer.model.forward(frames=torch.from_numpy(tensor).unsqueeze(0).float().to(infer.device))
            hm = pred[0, 0].detach().cpu().numpy()
            rect = infer._predict_location(hm)
            x, y, w, h, _ = rect
            points = {"official": None if not w or not h else (int((x + w / 2) * sx), int((y + h / 2) * sy)),
                      "weighted": weighted_point(hm, rect, sx, sy),
                      "dark": dark_point(hm, rect, sx, sy)}
            if known is not None:
                assert points["official"] == (tuple(known[fid]) if known[fid] is not None else None), (name, fid, points["official"], known[fid])
            for key, point in points.items():
                rows[key].append((labels[fid], point))
            details.append({"frame": fid, "gt": [int(labels[fid]["Visibility"]), float(labels[fid]["X"]), float(labels[fid]["Y"])],
                            "blob": blob_shape(hm, rect), **points})
        scores = {key: {"strict_4px": score_at(value, 4), "diagnostic_8px": score_at(value, 8)}
                  for key, value in rows.items()}
        if name in saved["clips"]:
            assert scores["official"]["strict_4px"] == saved["clips"][name]["balltrack"]
        return {"video_frames": n, "scores": scores, "details": details}
    finally:
        cap.release()


def main():
    prior_cache = ROOT / "balltrack_blurball_train_oracle.json"
    saved = (json.loads(prior_cache.read_text()) if prior_cache.is_file() else {"clips": {}}) if MEDIAN_MODE == "lowres" else {"clips": {}}
    prior = base.prior
    infer = prior.BallInferencer(str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"),
                                str(prior.WEIGHT), device=os.environ.get("BALLTRACK_DEVICE", "cuda"), thre=0.5, batchsize=1)
    report = {"protocol": f"Fixed official / weighted / 3x3 sigma=.8 DARK-style decoder; same BallTrack heatmap, public RacketVision clips; median={MEDIAN_MODE}; <4px primary, <8px diagnostic", "clips": {}}
    for name in NAMES:
        report["clips"][name] = run_clip(infer, name, saved)
        print(name, {key: report["clips"][name]["scores"][key]["strict_4px"]["f1"]
                     for key in ("official", "weighted", "dark")}, flush=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
