"""Exploratory architecture ranking under dense pseudo labels versus sparse human anchors."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_racketvision_leakage_ball_lstm import build_windows, score


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(40, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
    def forward(self, x): return self.net(x).reshape(-1, 5, 2)


class Recurrent(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.embed = nn.Linear(2, 96)
        cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = cls(96, 96, num_layers=2, batch_first=True, dropout=.1)
        self.head = nn.Linear(96, 10)
    def forward(self, x):
        y, _ = self.rnn(self.embed(x)); return self.head(y[:, -1]).reshape(-1, 5, 2)


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(2, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 96, 5, padding=2), nn.ReLU())
        self.head = nn.Linear(96, 10)
    def forward(self, x): return self.head(self.net(x.transpose(1, 2))[:, :, -1]).reshape(-1, 5, 2)


def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def train(model, x, y, indices, epochs, device):
    seed_all(); model = model.to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x[indices]), torch.from_numpy(y[indices])), batch_size=1024, shuffle=True, num_workers=0, pin_memory=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    weights = torch.linspace(1, .5, 5, device=device).view(1, 5, 1)
    curve = []
    for _ in range(epochs):
        model.train(); total = count = 0
        for bx, by in loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = (((model(bx) - by) ** 2) * weights).mean()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1); optimizer.step()
            total += float(loss) * len(bx); count += len(bx)
        curve.append(total / count)
    return model, curve


@torch.no_grad()
def predict(model, x, indices, device):
    model.eval(); chunks = []
    for bx in DataLoader(torch.from_numpy(x[indices]), batch_size=2048):
        chunks.append(model(bx.to(device)).cpu().numpy())
    return np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sport", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    x, y, uids, starts, human, split_of = build_windows(args.root, args.sport)
    indices = np.arange(len(x))
    group_train = np.asarray([i for i in indices if split_of[int(uids[i])] in {"train", "val"}])
    rng = np.random.RandomState(42); random_test = rng.choice(indices, size=int(np.ceil(.2 * len(indices))), replace=False)
    # Match sklearn train_test_split test membership exactly by calling it rather than relying on order assumptions.
    from sklearn.model_selection import train_test_split
    _, random_test = train_test_split(indices, test_size=.2, random_state=42, shuffle=True)
    official_test = {uid for uid, split in split_of.items() if split == "test"}
    eval_idx = np.asarray([i for i in random_test if int(uids[i]) in official_test])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factories = {"mlp": MLP, "gru": lambda: Recurrent("gru"), "lstm": lambda: Recurrent("lstm"), "tcn": TCN}
    output = {"sport": args.sport, "epochs": args.epochs, "seed": 42, "device": str(device), "protocol": "Four architectures trained only on dense pseudo futures; clip-disjoint metadata train+val; fixed official-test/random-held-out windows", "methods": {}}
    for name, factory in factories.items():
        model, curve = train(factory(), x, y, group_train, args.epochs, device)
        result = score(predict(model, x, eval_idx, device), y, eval_idx, uids, starts, human)
        output["methods"][name] = {**result, "loss_curve": curve}
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(args.sport, name, result["pseudo_ADE_px"], result["human_anchor_clip_macro_ADE_px"], flush=True)
        del model; torch.cuda.empty_cache()
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
