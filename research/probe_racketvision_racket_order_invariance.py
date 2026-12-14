"""Check racket-history permutation invariance of released CrossLSTM weights."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch


class BallTrajectoryDataset:
    def __init__(self, samples=None, **_):
        self.samples = samples or []


def main():
    parser = argparse.ArgumentParser()
    for arg in ("code", "pkl", "checkpoint", "sport", "output"):
        parser.add_argument(f"--{arg}", required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.code)
    from model.cross_lstm import TrajectoryPredictorLSTMAttention

    with Path(args.pkl).open("rb") as stream:
        samples = pickle.load(stream)["test_samples"][:64]
    history_len = len(samples[0]["history"])
    future_len = len(samples[0]["future"])
    ball = torch.from_numpy(np.stack([s["history"] for s in samples]).astype(np.float32))
    racket = torch.from_numpy(np.stack([s["history_rkt"] for s in samples]).astype(np.float32))
    rng = np.random.default_rng(42)
    permutation = rng.permutation(history_len).copy()
    model = TrajectoryPredictorLSTMAttention(
        pred_len=future_len, embed_dim=64, lstm_hidden_size=512,
        lstm_num_layers=2, nhead=4, dropout=.1, min_loss_weight=.5)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        original = model._forward(ball, racket).numpy()
        shuffled = model._forward(ball, racket[:, permutation]).numpy()
    difference = np.abs(original - shuffled)
    result = {
        "protocol": "racketvision_racket_order_invariance_freeze_2026-09-24.json",
        "sport": args.sport, "checkpoint_epoch": ckpt.get("meta", {}).get("epoch"),
        "samples": len(samples), "history_len": history_len,
        "permutation": permutation.tolist(),
        "max_abs_normalized": float(difference.max()),
        "mean_abs_normalized": float(difference.mean()),
        "max_abs_pixel_coordinate": float((difference * np.array([1920, 1080], np.float32)).max()),
        "alpha": float(model.alpha.detach().item())
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
