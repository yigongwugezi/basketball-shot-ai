"""Frozen public BallTrack and BlurBall outputs: diagnostic oracle only."""

import csv
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import eval_balltrack_direct_threshold as base


SOURCE = Path(r"local/data/public_data/downloads/racketvision_balltrack_val/tabletennis")
BLUR = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
OUTPUT = BLUR / "balltrack_blurball_oracle_tabletennis_val.json"
NAMES = ("match6_000", "match22_001", "match34_000", "match39_000", "match49_000")


def point_correct(row, point):
    return bool(int(row["Visibility"])) and point is not None and math.dist(
        point, (float(row["X"]), float(row["Y"]))
    ) < 4


def oracle_kind(row, point_a, point_b):
    visible = bool(int(row["Visibility"]))
    if visible:
        if point_correct(row, point_a) or point_correct(row, point_b):
            return "tp"
        return "fp1" if point_a is not None or point_b is not None else "fn"
    return "tn" if point_a is None or point_b is None else "fp2"


def run_clip(infer, name):
    cap = cv2.VideoCapture(str(SOURCE / "videos" / f"{name}.mp4"))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = width / infer.width, height / infer.height

    def read(i):
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, image = cap.read()
        assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == int(i) + 1, (name, i)
        return cv2.resize(image, (infer.width, infer.height)).astype(np.float32) / 255.0

    try:
        indices = np.linspace(0, n - 1, 100, dtype=int)
        stack = np.stack([np.uint8(read(i) * 255) for i in indices])
        stack.partition((49, 50), axis=0)
        median = (stack[49].astype(np.float32) + stack[50]) * (0.5 / 255.0)
        median = np.moveaxis(median[None], -1, 1)
        del stack

        @lru_cache(maxsize=8)
        def frame(i):
            return read(i)

        with (SOURCE / "labels" / f"{name}_ball.csv").open(newline="") as f:
            labels = {int(row["Frame"]): row for row in csv.DictReader(f)}
        assert len(labels) == 25 and min(labels) >= 3 and max(labels) < n
        blur = json.loads((BLUR / f"racketvision_{name}_eval_step3.json").read_text())
        blur_points = {
            item["frame"]: (item["x"], item["y"]) if item["visible"] else None
            for item in blur["predictions"]
        }
        assert set(labels) <= set(blur_points)
        ball_rows, blur_rows, oracle_counts = [], [], {key: 0 for key in ("tp", "tn", "fp1", "fp2", "fn")}
        details = []
        for fid in sorted(labels):
            sequence = np.stack([frame(i) for i in range(fid - 3, fid + 1)])
            tensor = np.concatenate([median, np.moveaxis(sequence, -1, 1)], 0).reshape(-1, infer.height, infer.width)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                prediction, _, _ = infer.model.forward(frames=torch.from_numpy(tensor).unsqueeze(0).float().to(infer.device))
            hm = prediction[0, 0].detach().cpu().numpy()
            x, y, w, h, _ = infer._predict_location(hm)
            ball = None if not w or not h else (int((x + w / 2) * sx), int((y + h / 2) * sy))
            other = blur_points[fid]
            row = labels[fid]
            ball_rows.append((row, ball))
            blur_rows.append((row, other))
            oracle_counts[oracle_kind(row, ball, other)] += 1
            details.append({"frame": fid, "gt_visible": bool(int(row["Visibility"])),
                            "gt": [float(row["X"]), float(row["Y"])],
                            "balltrack": ball, "blurball": other,
                            "balltrack_correct": point_correct(row, ball),
                            "blurball_correct": point_correct(row, other)})
        ball_score = base.score(ball_rows)
        blur_score = base.score(blur_rows)
        assert abs(blur_score["f1"] - blur["strict_4px"]["f1"]) < 1e-12, name
        tp = oracle_counts["tp"]
        oracle_f1 = 2 * tp / (2 * tp + oracle_counts["fp1"] + oracle_counts["fp2"] + oracle_counts["fn"])
        return {"video_frames": n, "labeled_frames": len(details), "balltrack": ball_score,
                "blurball": blur_score, "oracle_counts": oracle_counts, "oracle_f1": oracle_f1,
                "balltrack_only_correct": sum(d["balltrack_correct"] and not d["blurball_correct"] for d in details),
                "blurball_only_correct": sum(d["blurball_correct"] and not d["balltrack_correct"] for d in details),
                "details": details}
    finally:
        cap.release()


def main():
    prior = base.prior
    infer = prior.BallInferencer(
        str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"),
        str(prior.WEIGHT), device="cuda", thre=0.5, batchsize=1,
    )
    report = {"protocol": "RacketVision public table-tennis val, BallTrack published 0.5 + 100 lowres-frame median vs saved BlurBall official eval; original <4px; GT oracle only", "clips": {}}
    for name in NAMES:
        report["clips"][name] = run_clip(infer, name)
        item = report["clips"][name]
        print(name, item["balltrack"]["f1"], item["blurball"]["f1"], item["oracle_f1"], flush=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
