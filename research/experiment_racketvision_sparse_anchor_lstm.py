"""Minimal gate: do sparse human future anchors beat dense tracker pseudo targets?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_racketvision_leakage_ball_lstm import (
    BallLSTM, SCALE, build_windows, predict, score, seed_all,
)


def make_anchor_targets(uids, starts, human):
    target = np.zeros((len(uids), 5, 2), np.float32)
    mask = np.zeros((len(uids), 5), np.float32)
    for i, (uid, start) in enumerate(zip(uids, starts)):
        for step in range(5):
            label = human[int(uid)].get(int(start) + 20 + step)
            if label and int(label[0]) == 1:
                target[i, step] = np.asarray(label[1:3], np.float32) / SCALE
                mask[i, step] = 1
    return target, mask


def train(x, pseudo, anchor, mask, indices, epochs, mode, device):
    seed_all()
    model = BallLSTM().to(device)
    ds = TensorDataset(*(torch.from_numpy(a[indices]) for a in (x, pseudo, anchor, mask)))
    loader = DataLoader(ds, batch_size=1024, shuffle=True, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    weights = torch.linspace(1.0, .5, 5, device=device).view(1, 5, 1)
    curve = []
    for _ in range(epochs):
        total = count = 0
        model.train()
        for bx, bp, ba, bm in loader:
            bx, bp, ba, bm = (z.to(device, non_blocking=True) for z in (bx, bp, ba, bm))
            pred = model(bx)
            human_count = bm.sum()
            if mode == "human_only" and human_count == 0:
                continue
            pseudo_loss = (((pred - bp) ** 2) * weights).mean()
            human_loss = (((pred - ba) ** 2) * bm[..., None]).sum() / human_count.clamp_min(1) / 2
            loss = human_loss if mode == "human_only" else pseudo_loss + human_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach().item() * len(bx)
            count += len(bx)
        curve.append(total / count)
    return model, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--sport", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    x, pseudo, uids, starts, human, split_of = build_windows(args.root, args.sport)
    anchor, mask = make_anchor_targets(uids, starts, human)
    all_idx = np.arange(len(x))
    _, random_test = train_test_split(all_idx, test_size=.2, random_state=42, shuffle=True)
    test_uids = {u for u, split in split_of.items() if split == "test"}
    eval_idx = np.asarray([i for i in random_test if int(uids[i]) in test_uids])
    group_train = np.asarray([i for i in all_idx if split_of[int(uids[i])] in {"train", "val"}])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results, curves = {}, {}
    for mode in ("human_only", "pseudo_plus_human_equal_weight"):
        model, curve = train(x, pseudo, anchor, mask, group_train, args.epochs, mode, device)
        results[mode] = score(predict(model, x, eval_idx, device), pseudo, eval_idx,
                              uids, starts, human)
        curves[mode] = curve
    out = {
        "sport": args.sport,
        "protocol": "clip-disjoint train; same fixed official-test evaluation subset as leakage experiment",
        "epochs": args.epochs,
        "group_train_windows": len(group_train),
        "group_train_visible_human_future_anchors": int(mask[group_train].sum()),
        "fixed_eval_windows": len(eval_idx),
        "methods": results,
        "loss_curves": curves,
        "gate": "exploratory fixed equal-weight baseline; no lambda tuning on test",
    }
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
