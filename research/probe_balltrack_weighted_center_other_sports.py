"""Frozen badminton-selected BallTrack decoder on two public RacketVision sports."""

import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from research import eval_balltrack_direct_threshold as base
from research.eval_balltrack_weighted_blob_center import weighted_point


ROOT = Path(r"local/data/public_data/downloads/racketvision_balltrack_val")
OUT = base.TRAIN_ROOT / "balltrack_weighted_center_other_sports.json"
CLIPS = (("tennis", "match17_000"), ("tabletennis", "match6_000"))


def run_clip(infer, sport, clip):
    cap = cv2.VideoCapture(str(ROOT / sport / "videos" / f"{clip}.mp4"))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = width / infer.width, height / infer.height

    def read(i):
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, image = cap.read()
        assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == int(i) + 1, (clip, i)
        return cv2.resize(image, (infer.width, infer.height)).astype(np.float32) / 255.0

    try:
        indices = np.linspace(0, n - 1, 100, dtype=int)
        stack = np.stack([np.uint8(read(i) * 255) for i in indices])
        stack.partition((49, 50), axis=0)
        median = (stack[49].astype(np.float32) + stack[50]) * (0.5 / 255.0)
        del stack
        median = np.moveaxis(median[None], -1, 1)

        @lru_cache(maxsize=8)
        def frame(i):
            return read(i)

        with (ROOT / sport / "labels" / f"{clip}_ball.csv").open(newline="") as f:
            labels = {int(r["Frame"]): r for r in csv.DictReader(f)}
        expected_labels = 25 if sport == "tabletennis" else 50
        assert len(labels) == expected_labels and max(labels) < n and min(labels) >= 3
        rows = {"official": [], "weighted": []}
        changed = []
        for f in sorted(labels):
            seq = np.stack([frame(i) for i in range(f - 3, f + 1)])
            data = np.concatenate([median, np.moveaxis(seq, -1, 1)], 0).reshape(-1, infer.height, infer.width)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                pred, _, _ = infer.model.forward(frames=torch.from_numpy(data).unsqueeze(0).float().to(infer.device))
            hm = pred[0, 0].detach().cpu().numpy()
            rect = infer._predict_location(hm)
            x, y, w, h, _ = rect
            official = None if not w or not h else (int((x + w / 2) * sx), int((y + h / 2) * sy))
            weighted = weighted_point(hm, rect, sx, sy)
            rows["official"].append((labels[f], official))
            rows["weighted"].append((labels[f], weighted))
            if official != weighted:
                changed.append({"frame": f, "official": official, "weighted": weighted})
        return {
            "video_frames": n,
            "label_frames": len(labels),
            "width": width,
            "height": height,
            "official": base.score(rows["official"]),
            "weighted": base.score(rows["weighted"]),
            "changed": changed,
        }
    finally:
        cap.release()


def main():
    prior = base.prior
    infer = prior.BallInferencer(
        str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"),
        str(prior.WEIGHT), device="cuda", thre=0.5, batchsize=1
    )
    report = {"protocol": "Frozen 0.5 published max blob vs response weighted center from badminton train; two official val clips; 100 lowres median frames per clip; original <4px", "clips": {}}
    for sport, clip in CLIPS:
        report["clips"][sport + "/" + clip] = run_clip(infer, sport, clip)
        item = report["clips"][sport + "/" + clip]
        print(sport, clip, item["official"]["f1"], item["weighted"]["f1"], flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
