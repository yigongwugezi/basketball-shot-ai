"""Frozen BlurBall checkpoint on one public RacketVision clip (diagnostic only)."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from omegaconf import OmegaConf


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
SRC = ROOT / "blurball_source" / "src"
sys.path[:0] = [str(ROOT / "deps"), str(SRC)]

from detectors.blurball_detector import BlurBallDetector  # noqa: E402
from detectors.blurball_postprocessor import BlurBallPostprocessor  # noqa: E402
from trackers import build_tracker  # noqa: E402
from utils.image import get_affine_transform  # noqa: E402


VIDEO = Path(r"local/data/public_data/downloads/racketvision_balltrack_val/tabletennis/videos/match6_000.mp4")
LABEL = Path(r"local/data/public_data/downloads/racketvision_balltrack_val/tabletennis/labels/match6_000_ball.csv")
OUTPUT = ROOT / "racketvision_match6_000_official_step3.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--labels", type=Path, default=LABEL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--pipeline", choices=("inference", "eval"), default="inference")
    parser.add_argument("--score", choices=("sum", "mean"), default="sum")
    args = parser.parse_args()
    with args.labels.open(newline="", encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))

    cfg = OmegaConf.create({})
    for key, name in (
        ("model", "model/blurball.yaml"),
        ("detector", "detector/blurball.yaml"),
        ("tracker", "tracker/online_blur.yaml"),
        ("runner", "runner/inference.yaml"),
        ("dataloader", "dataloader/default.yaml"),
        ("transform", "transform/default.yaml"),
    ):
        cfg[key] = OmegaConf.load(SRC / "configs" / name)
    cfg.detector.model_path = str(ROOT / "blurball_best")
    # The official inference YAML defaults to step=3 and threshold=0.5.
    assert cfg.detector.step == 3 and cfg.detector.postprocessor.score_threshold == 0.5

    if args.score == "mean":
        original_detect = BlurBallPostprocessor._detect_blob_concomp

        def detect_with_mean(self, hm):
            xys, angles, lengths, scores = original_detect(self, hm)
            if scores:
                _, binary = cv2.threshold(hm, self._score_threshold, 1, cv2.THRESH_BINARY)
                n, components = cv2.connectedComponents(binary.astype(np.uint8))
                areas = np.bincount(components.ravel(), minlength=n)[1:]
                assert len(scores) == len(areas)
                scores = [float(score / area) for score, area in zip(scores, areas)]
            return xys, angles, lengths, scores

        BlurBallPostprocessor._detect_blob_concomp = detect_with_mean
    detector = BlurBallDetector(cfg)
    # Official tracker uses deprecated np.Inf; restore alias without changing its logic.
    np.Inf = np.inf
    tracker = build_tracker(cfg)
    cap = cv2.VideoCapture(str(args.video))
    assert cap.isOpened()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    center = np.array([width / 2, height / 2], dtype=np.float32)
    inv = get_affine_transform(center, max(height, width), 0, [512, 288], inv=1)
    trans = torch.tensor(np.stack([inv] * 3))[None, :]
    if args.pipeline == "inference":
        preprocess = T.Compose(
            [T.ToPILImage(), T.Resize((288, 512)), T.ToTensor(),
             T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
        )
    else:
        # The official eval dataloader reads RGB PNGs and applies this affine warp.
        forward = get_affine_transform(center, max(height, width), 0, [512, 288])
        preprocess = T.Compose(
            [T.ToPILImage(), T.ToTensor(),
             T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
        )
    frames = []
    outputs = []
    count = 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.pipeline == "eval":
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.warpAffine(frame, forward, (512, 288), flags=cv2.INTER_LINEAR)
            frames.append(preprocess(frame))
            count += 1
            if len(frames) == 3:
                x = torch.cat(frames, dim=0).unsqueeze(0)
                batch, _ = detector.run_tensor(x, trans)
                for phase in range(3):
                    pred = tracker.update(batch[0][phase])
                    outputs.append({"frame": len(outputs), "x": float(pred["x"]),
                                    "y": float(pred["y"]), "visible": bool(pred["visi"]),
                                    "score": float(pred["score"])})
                frames.clear()
    cap.release()
    assert len(outputs) == (count // 3) * 3 and count > 0, (count, len(outputs))
    assert all(0 <= int(row["Frame"]) < count for row in labels)
    labels = [row for row in labels if int(row["Frame"]) < len(outputs)]

    rows = []
    for row in labels:
        fid = int(row["Frame"])
        p = outputs[fid]
        gt_visible = int(row["Visibility"]) == 1
        distance = float(np.hypot(p["x"] - float(row["X"]), p["y"] - float(row["Y"]))) if p["visible"] and gt_visible else None
        rows.append({"frame": fid, "gt_visible": gt_visible, "pred_visible": p["visible"], "distance": distance})
    tp = sum(r["distance"] is not None and r["distance"] < 4 for r in rows)
    fp = sum(r["pred_visible"] and (not r["gt_visible"] or r["distance"] >= 4) for r in rows)
    # The released Evaluator counts a visible but mislocalized prediction as FP1
    # only; FN means no prediction on a visible GT frame.
    fn = sum(r["gt_visible"] and not r["pred_visible"] for r in rows)
    report = {"source": f"BlurBall checkpoint {args.pipeline} step=3 / threshold=0.5 / blob score={args.score}",
              "video": str(args.video), "labels": str(args.labels), "frames": count,
              "evaluated_frames": len(outputs),
              "label_rows": len(rows), "strict_4px": {"tp": tp, "fp": fp, "fn": fn,
              "f1": 2 * tp / (2 * tp + fp + fn)},
              "rows": rows, "predictions": outputs}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "predictions")}, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
