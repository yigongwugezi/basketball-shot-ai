"""Train trajectory predictors on three SAM2++ output sources and cross-score them."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SCALE = np.array([1280.0, 720.0], np.float32)
SOURCES = ("mask", "box", "point")


class LSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.embed = nn.Linear(2, 96); self.rnn = nn.LSTM(96, 96, 2, batch_first=True, dropout=.1); self.head = nn.Linear(96, 10)
    def forward(self, x):
        y, _ = self.rnn(self.embed(x)); return self.head(y[:, -1]).reshape(-1, 5, 2)


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def read_point(row: dict, source: str):
    if source == "point":
        value = row.get("predicted_point_xy")
    elif source == "box":
        value = row.get("predicted_box_xyxy")
        if value is not None: value = [(value[0] + value[2]) / 2, (value[1] + value[3]) / 2]
    else:
        value = row.get("predicted_mask_box_xyxy")
        if value is not None: value = [(value[0] + value[2]) / 2, (value[1] + value[3]) / 2]
    return None if value is None else np.asarray(value, np.float32)


def load_video(data_root: Path, probe_root: Path, video_id: str):
    proxy = {}
    for source in SOURCES:
        rows = [json.loads(line) for line in (probe_root / f"{video_id}_{source}.jsonl").read_text().splitlines()]
        proxy[source] = [read_point(row, source) for row in rows]
    points = np.load(data_root / "Points" / f"{video_id}.npz")
    traj, vis = points["trajs_2d"], points["visibs"].astype(bool)
    human = [traj[f, 0].astype(np.float32) if vis[f, 0] else None for f in range(len(traj))]
    return proxy, human


def windows(videos: dict, source: str, require_common: bool, require_human: bool = True):
    x, targets, uids = [], {s: [] for s in SOURCES}, []
    targets["human"] = []
    for video_id, (proxy, human) in videos.items():
        length = len(human)
        for start in range(length - 24):
            history = proxy[source][start:start + 20]
            if any(p is None for p in history): continue
            future_indices = range(start + 20, start + 25)
            if require_common:
                if any(proxy[s][f] is None for s in SOURCES for f in range(start, start + 20)): continue
                if any(proxy[s][f] is None for s in SOURCES for f in future_indices): continue
                if require_human and any(human[f] is None for f in future_indices): continue
            elif any(proxy[source][f] is None for f in future_indices):
                continue
            x.append(np.stack(history) / SCALE); uids.append(video_id)
            for s in SOURCES:
                vals = [proxy[s][f] for f in future_indices]
                targets[s].append(np.stack(vals) / SCALE if all(v is not None for v in vals) else np.full((5, 2), np.nan, np.float32))
            vals = [human[f] for f in future_indices]
            targets["human"].append(np.stack(vals) / SCALE if all(v is not None for v in vals) else np.full((5, 2), np.nan, np.float32))
    return np.asarray(x, np.float32), {k: np.asarray(v, np.float32) for k, v in targets.items()}, np.asarray(uids)


def train_model(x, y, epochs, device, seed):
    seed_all(seed); model = LSTM().to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=512, shuffle=True)
    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device); opt.zero_grad(set_to_none=True)
            loss = ((model(bx) - by) ** 2).mean(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def predict(model, x, device):
    return np.concatenate([model(b.to(device)).cpu().numpy() for b in DataLoader(torch.from_numpy(x), batch_size=1024)])


def video_macro(pred, target, uids):
    error = np.linalg.norm((pred - target) * SCALE, axis=-1).mean(axis=1)
    groups = defaultdict(list)
    for uid, value in zip(uids, error): groups[uid].append(float(value))
    return float(np.mean([np.mean(v) for v in groups.values()]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", type=Path, required=True); ap.add_argument("--probe-root", type=Path, required=True); ap.add_argument("--selection", type=Path, required=True); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    selection = json.loads(a.selection.read_text())
    train_ids = [v["video_id"] for split in ("train", "calibration") for v in selection["selected"][split]]
    test_ids = [v["video_id"] for v in selection["selected"]["test"]]
    train_videos = {uid: load_video(a.data_root, a.probe_root, uid) for uid in train_ids}
    test_videos = {uid: load_video(a.data_root, a.probe_root, uid) for uid in test_ids}
    eval_sets = {s: windows(test_videos, s, True) for s in SOURCES}
    # All common eval sets have the same windows; source only changes input history.
    result = {"protocol": "Train one identical LSTM per SAM2++ output source on the selection's train+calibration videos; identical common proxy-available training windows; cross-score on identical common proxy-available and human-visible test windows against all proxy sources and official human point GT", "epochs": a.epochs, "seed": a.seed, "models": {}}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for source in SOURCES:
        train_x, train_y, _ = windows(train_videos, source, True, False)
        model = train_model(train_x, train_y[source], a.epochs, device, a.seed)
        eval_x, eval_targets, eval_uids = eval_sets[source]
        pred = predict(model, eval_x, device)
        scores = {reference: video_macro(pred, eval_targets[reference], eval_uids) for reference in (*SOURCES, "human")}
        result["models"][source] = {"train_windows": len(train_x), "test_common_windows": len(eval_x), "video_macro_ADE_px_by_reference": scores}
        a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(source, scores, flush=True)
        del model; torch.cuda.empty_cache()
    rankings = {}
    for reference in (*SOURCES, "human"):
        rankings[reference] = sorted(SOURCES, key=lambda source: result["models"][source]["video_macro_ADE_px_by_reference"][reference])
    result["rankings_best_to_worst"] = rankings
    result["proxy_source_winner_is_same_source"] = {s: rankings[s][0] == s for s in SOURCES}
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
