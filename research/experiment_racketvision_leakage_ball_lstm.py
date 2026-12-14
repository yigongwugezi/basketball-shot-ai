"""Controlled RacketVision leakage experiment on one fixed clip-held-out test set.

Two identical ball-only LSTMs are trained from the public dense tracker trajectories:
one with a random overlapping-window split and one without any test-clip windows.
Both are scored on the same random-held-out windows from official metadata test clips,
against both dense tracker targets and sparse human future anchors.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SCALE = np.array([1920.0, 1080.0], dtype=np.float32)


class BallLSTM(nn.Module):
    def __init__(self, pred_len=5):
        super().__init__()
        self.embed = nn.Linear(2, 128)
        self.lstm = nn.LSTM(128, 128, num_layers=2, batch_first=True, dropout=0.1)
        self.decoder = nn.Linear(128, pred_len * 2)
        self.pred_len = pred_len

    def forward(self, x):
        y, _ = self.lstm(self.embed(x))
        return self.decoder(y[:, -1]).reshape(-1, self.pred_len, 2)


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_windows(root: Path, sport: str):
    info = json.loads((root / "annotations/dataset_info.json").read_text())
    split_of = {int(uid): split for split, uids in info["splits"].items() for uid in uids}
    xs, ys, uids, starts, human = [], [], [], [], {}
    for clip in info["clips"]:
        if clip["sport"] != sport:
            continue
        uid, match, rnd = int(clip["clip_uid"]), clip["match_id"], clip["round_id"]
        track = pd.read_csv(root / sport / "interp_ball" / match / rnd / "results.csv")
        xy = track[["X", "Y"]].to_numpy(np.float32)
        occupied = ((track.X != 0) | (track.Y != 0) | (track.Visibility != 0)).to_numpy()
        ann = json.loads((root / "annotations/clip_annot" / f"{uid}.json").read_text())
        human[uid] = {int(f): tuple(v["ball"]) for f, v in ann["annotation"].items()}
        for start in range(len(track) - 25 + 1):
            if occupied[start:start + 25].all():
                xs.append(xy[start:start + 20] / SCALE)
                ys.append(xy[start + 20:start + 25] / SCALE)
                uids.append(uid)
                starts.append(start)
    return (np.asarray(xs, np.float32), np.asarray(ys, np.float32),
            np.asarray(uids), np.asarray(starts), human, split_of)


def train_model(x, y, indices, epochs, device):
    seed_all()
    model = BallLSTM().to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x[indices]), torch.from_numpy(y[indices])),
                        batch_size=1024, shuffle=True, num_workers=0, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    weights = torch.linspace(1.0, 0.5, 5, device=device).view(1, 5, 1)
    losses = []
    for _ in range(epochs):
        model.train()
        total = count = 0
        for bx, by in loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = (((model(bx) - by) ** 2) * weights).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(bx)
            count += len(bx)
        losses.append(total / count)
    return model, losses


@torch.no_grad()
def predict(model, x, indices, device):
    model.eval()
    out = []
    loader = DataLoader(torch.from_numpy(x[indices]), batch_size=2048, shuffle=False)
    for bx in loader:
        out.append(model(bx.to(device)).cpu().numpy())
    return np.concatenate(out)


def score(pred, target, eval_idx, uids, starts, human):
    ppx, tpx = pred * SCALE, target[eval_idx] * SCALE
    dist = np.linalg.norm(ppx - tpx, axis=-1)
    anchor_dist, clip_anchor = [], defaultdict(list)
    for row, idx in enumerate(eval_idx):
        uid, start = int(uids[idx]), int(starts[idx])
        for step in range(5):
            label = human[uid].get(start + 20 + step)
            if label and int(label[0]) == 1:
                e = float(np.linalg.norm(ppx[row, step] - np.asarray(label[1:3])))
                anchor_dist.append(e)
                clip_anchor[uid].append(e)
    return {
        "pseudo_ADE_px": float(dist.mean()),
        "pseudo_FDE_px": float(dist[:, -1].mean()),
        "human_anchor_count": len(anchor_dist),
        "human_anchor_micro_ADE_px": float(np.mean(anchor_dist)),
        "human_anchor_median_error_px": float(np.median(anchor_dist)),
        "human_anchor_p95_error_px": float(np.quantile(anchor_dist, .95)),
        "human_anchor_clip_macro_ADE_px": float(np.mean([np.mean(v) for v in clip_anchor.values()])),
        "human_anchor_clips": len(clip_anchor),
    }


def constant_velocity(x):
    velocity = x[:, -1] - x[:, -2]
    return np.stack([x[:, -1] + velocity * step for step in range(1, 6)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--sport", default="badminton")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    seed_all()
    x, y, uids, starts, human, split_of = build_windows(args.root, args.sport)
    all_idx = np.arange(len(x))
    random_train, random_test = train_test_split(all_idx, test_size=.2, random_state=42, shuffle=True)
    official_test_uids = {uid for uid, split in split_of.items() if split == "test"}
    eval_idx = np.asarray([i for i in random_test if int(uids[i]) in official_test_uids])
    group_train = np.asarray([i for i in all_idx if split_of[int(uids[i])] in {"train", "val"}])
    assert not (set(uids[group_train]) & set(uids[eval_idx]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random_model, random_loss = train_model(x, y, random_train, args.epochs, device)
    group_model, group_loss = train_model(x, y, group_train, args.epochs, device)
    pred_random = predict(random_model, x, eval_idx, device)
    pred_group = predict(group_model, x, eval_idx, device)
    pred_cv = constant_velocity(x[eval_idx])

    out = {
        "sport": args.sport,
        "device": str(device),
        "architecture": "official TPLSTM ball_only dimensions: Linear(2,128), 2-layer LSTM(128), linear 5x2",
        "training": {"epochs": args.epochs, "batch_size": 1024, "optimizer": "Adam lr=1e-3",
                     "weighted_future_mse": "linear weights 1.0 to 0.5"},
        "window_counts": {"all": len(all_idx), "random_train": len(random_train),
                          "group_train": len(group_train), "fixed_eval": len(eval_idx)},
        "fixed_eval_definition": "official metadata test clips intersect random 20% held-out windows",
        "random_train_test_clip_overlap": len(set(uids[random_train]) & set(uids[eval_idx])),
        "group_train_test_clip_overlap": len(set(uids[group_train]) & set(uids[eval_idx])),
        "random_window_model": score(pred_random, y, eval_idx, uids, starts, human),
        "clip_disjoint_model": score(pred_group, y, eval_idx, uids, starts, human),
        "constant_velocity": score(pred_cv, y, eval_idx, uids, starts, human),
        "final_training_loss": {"random": random_loss[-1], "clip_disjoint": group_loss[-1]},
        "loss_curves": {"random": random_loss, "clip_disjoint": group_loss},
        "interpretation_limit": "diagnostic one-seed experiment; sparse human anchors are the trusted endpoint",
    }
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
