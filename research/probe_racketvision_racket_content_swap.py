"""Published-checkpoint sensitivity to swapping racket histories across samples."""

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
        samples = pickle.load(stream)["test_samples"]
    n = len(samples)
    ball = np.stack([s["history"] for s in samples]).astype(np.float32)
    racket = np.stack([s["history_rkt"] for s in samples]).astype(np.float32)
    future = np.stack([s["future"] for s in samples]).astype(np.float32)
    rng = np.random.default_rng(42)
    donors = rng.permutation(n)
    while np.any(donors == np.arange(n)):
        donors = rng.permutation(n)
    same_match = np.mean([str(samples[i]["match"]) == str(samples[donors[i]]["match"])
                          for i in range(n)])
    model = TrajectoryPredictorLSTMAttention(
        pred_len=future.shape[1], embed_dim=64, lstm_hidden_size=512,
        lstm_num_layers=2, nhead=4, dropout=.1, min_loss_weight=.5)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    predictions = {}
    with torch.no_grad():
        for condition, rack in (("original", racket), ("cross_sample_swap", racket[donors])):
            batches = []
            for start in range(0, n, 512):
                b = torch.from_numpy(ball[start:start+512]).to(device)
                r = torch.from_numpy(rack[start:start+512]).to(device)
                batches.append(model._forward(b, r).cpu().numpy())
            predictions[condition] = np.concatenate(batches)
    scale = np.array([1920., 1080.], np.float32)
    error = {condition: np.linalg.norm((prediction-future)*scale, axis=-1)
             for condition, prediction in predictions.items()}
    change = np.linalg.norm((predictions["original"]-predictions["cross_sample_swap"])*scale, axis=-1)
    output = {
        "protocol": "racketvision_racket_content_swap_freeze_2026-09-24.json",
        "sport": args.sport, "samples": n, "same_match_donor_fraction": float(same_match),
        "alpha": float(model.alpha.detach().item()),
        "metrics": {condition: {"pseudo_ADE_px": float(e.mean()),
                                "pseudo_FDE_px": float(e[:, -1].mean())}
                    for condition, e in error.items()},
        "prediction_change_px": {"mean_over_steps": float(change.mean()),
                                 "median_over_samples_of_step_mean": float(np.median(change.mean(axis=1))),
                                 "p95_over_samples_of_step_mean": float(np.percentile(change.mean(axis=1), 95))}
    }
    Path(args.output).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
