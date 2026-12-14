"""Cross-score trajectory predictors trained on two independent ITTO tracker proxies."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SOURCES = ("cotracker_online", "tapir")


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(2, 96)
        self.rnn = nn.LSTM(96, 96, 2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(96, 10)

    def forward(self, x):
        y, _ = self.rnn(self.embed(x))
        return self.head(y[:, -1]).reshape(-1, 5, 2)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_video(root: Path, video_id: str):
    proxy = {}
    visibility = {}
    human = human_visibility = None
    for source in SOURCES:
        data = np.load(root / f"{video_id}_{source}.npz")
        proxy[source] = data["tracks_xy_256"].astype(np.float32) / 255.0
        visibility[source] = data["visible"].astype(bool)
        current_human = data["human_xy_256"].astype(np.float32) / 255.0
        current_visibility = data["human_visible"].astype(bool)
        if human is None:
            human, human_visibility = current_human, current_visibility
        elif not np.array_equal(human, current_human) or not np.array_equal(
            human_visibility, current_visibility
        ):
            raise RuntimeError(f"human arrays differ by proxy: {video_id}")
    return proxy, visibility, human, human_visibility


def make_windows(videos: dict, input_source: str, require_human: bool):
    x = []
    targets = {source: [] for source in SOURCES}
    targets["human"] = []
    uids = []
    for video_id, (proxy, visibility, human, human_visibility) in videos.items():
        tracks, frames = proxy[input_source].shape[:2]
        for track in range(tracks):
            for start in range(frames - 24):
                indices = slice(start, start + 25)
                if any(not visibility[source][track, indices].all() for source in SOURCES):
                    continue
                if require_human and not human_visibility[track, indices].all():
                    continue
                x.append(proxy[input_source][track, start : start + 20])
                for source in SOURCES:
                    targets[source].append(proxy[source][track, start + 20 : start + 25])
                targets["human"].append(human[track, start + 20 : start + 25])
                uids.append(video_id)
    return (
        np.asarray(x, np.float32),
        {key: np.asarray(value, np.float32) for key, value in targets.items()},
        np.asarray(uids),
    )


def train_model(x, y, epochs: int, seed: int, device):
    seed_all(seed)
    model = LSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=512,
        shuffle=True,
    )
    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(bx) - by) ** 2).mean()
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict(model, x, device):
    return np.concatenate(
        [model(batch.to(device)).cpu().numpy() for batch in DataLoader(torch.from_numpy(x), batch_size=1024)]
    )


def per_video_ade(pred, target, uids):
    error = np.linalg.norm((pred - target) * 255.0, axis=-1).mean(axis=1)
    groups = defaultdict(list)
    for uid, value in zip(uids, error):
        groups[str(uid)].append(float(value))
    return {uid: float(np.mean(values)) for uid, values in sorted(groups.items())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    train_ids = [row["video_id"] for row in selection["selected"]["train"]]
    test_ids = [row["video_id"] for row in selection["selected"]["test"]]
    train_videos = {uid: load_video(args.proxy_root, uid) for uid in train_ids}
    test_videos = {uid: load_video(args.proxy_root, uid) for uid in test_ids}
    result = {
        "protocol": "Frozen ITTO-MOSE V1 cross-tracker affinity pilot; common visible windows; video-macro scoring",
        "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "amendment_sha256": hashlib.sha256(args.amendment.read_bytes()).hexdigest(),
        "epochs": args.epochs,
        "seed": args.seed,
        "models": {},
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for source in SOURCES:
        train_x, train_targets, _ = make_windows(train_videos, source, False)
        test_x, test_targets, test_uids = make_windows(test_videos, source, True)
        model = train_model(train_x, train_targets[source], args.epochs, args.seed, device)
        pred = predict(model, test_x, device)
        by_reference = {}
        for reference in (*SOURCES, "human"):
            video_scores = per_video_ade(pred, test_targets[reference], test_uids)
            by_reference[reference] = {
                "video_macro_ADE_px_256": float(np.mean(list(video_scores.values()))),
                "per_video_ADE_px_256": video_scores,
            }
        result["models"][source] = {
            "train_common_windows": len(train_x),
            "test_common_human_visible_windows": len(test_x),
            "by_reference": by_reference,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(source, {key: round(row["video_macro_ADE_px_256"], 3) for key, row in by_reference.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    rankings = {}
    for reference in (*SOURCES, "human"):
        rankings[reference] = sorted(
            SOURCES,
            key=lambda source: result["models"][source]["by_reference"][reference]["video_macro_ADE_px_256"],
        )
    human_best = result["models"][rankings["human"][0]]["by_reference"]["human"]["video_macro_ADE_px_256"]
    result["rankings_best_to_worst"] = rankings
    result["same_source_winner"] = {source: rankings[source][0] == source for source in SOURCES}
    result["human_regret_percent_when_selected_by_proxy"] = {
        reference: 100
        * (
            result["models"][rankings[reference][0]]["by_reference"]["human"]["video_macro_ADE_px_256"]
            / human_best
            - 1
        )
        for reference in SOURCES
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
