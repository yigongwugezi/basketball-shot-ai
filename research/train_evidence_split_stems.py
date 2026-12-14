"""Train only the exact-split current/history stems on clean public labels."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS
from torch.utils.data import DataLoader, Dataset

from build_tracknet_selector_training_set import model_input
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS
from evidence_split_tracknet import EvidenceSplitTrackNet


class CleanAnchors(Dataset):
    def __init__(self, root, rows, cfg):
        unique = {(row["clip"], row["frame"]): row for row in rows}
        self.samples = list(unique.values())
        self.root, self.cfg, self.medians = root, cfg, {}
        for clip_name in sorted({row["clip"] for row in self.samples}):
            paths = sorted((root / "Dataset/game7" / clip_name).glob("*.jpg"),
                           key=lambda path: int(path.stem))
            images = [cv2.imread(str(path)) for path in paths[::5]]
            resized = [cv2.resize(image, (cfg.width, cfg.height)) for image in images]
            self.medians[clip_name] = np.median(np.stack(resized), axis=0).astype(np.float32) / 255

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        clip = self.root / "Dataset/game7" / row["clip"]
        frame = row["frame"]
        images = [cv2.imread(str(clip / f"{i:04d}.jpg")) for i in range(frame - 3, frame + 1)]
        height, width = images[-1].shape[:2]
        frames = model_input(self.cfg, self.medians[row["clip"]], images, images[-1])
        x = row["gt_xy"][0] * self.cfg.width / width
        y = row["gt_xy"][1] * self.cfg.height / height
        return torch.from_numpy(frames), torch.tensor((x, y), dtype=torch.float32)


def heatmaps(coords, height, width, sigma=3.5):
    yy, xx = torch.meshgrid(torch.arange(height, device=coords.device),
                            torch.arange(width, device=coords.device), indexing="ij")
    distance = (xx[None] - coords[:, 0, None, None]) ** 2 + (yy[None] - coords[:, 1, None, None]) ** 2
    return torch.exp(-.5 * distance / sigma ** 2)[:, None]


def wbce(prediction, target):
    prediction = prediction.clamp(1e-7, 1 - 1e-7)
    loss = -((1 - prediction) ** 2 * target * prediction.log()
             + prediction ** 2 * (1 - target) * (1 - prediction).log())
    return loss.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selector-data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for row in json.loads(args.selector_data.read_text(encoding="utf-8"))["results"]
            if row["split"] == "train" and row["variant"] == "clean"]

    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401 - registers TrackNetV3
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    base = MODELS.build(cfg.model)
    base.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"])
    network = EvidenceSplitTrackNet(base)
    for parameter in network.parameters():
        parameter.requires_grad = False
    for parameter in network.first.history_adapter.parameters():
        parameter.requires_grad = True
    for parameter in network.first.current_adapter.parameters():
        parameter.requires_grad = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network.to(device).eval()
    loader = DataLoader(CleanAnchors(args.root, rows, cfg), batch_size=2, shuffle=True,
                        num_workers=0, pin_memory=device == "cuda")
    optimizer = torch.optim.Adam((p for p in network.parameters() if p.requires_grad), lr=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    weights = {"current": .5, "history": .5}
    history = []
    for epoch in range(args.epochs):
        totals = {mode: 0.0 for mode in weights}
        for frames, coords in loader:
            frames, coords = frames.to(device), coords.to(device)
            target = heatmaps(coords, cfg.height, cfg.width)
            optimizer.zero_grad(set_to_none=True)
            for mode, weight in weights.items():
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    loss = wbce(network(frames, mode), target) * weight
                scaler.scale(loss).backward()
                totals[mode] += float(loss.detach())
            scaler.step(optimizer)
            scaler.update()
        epoch_result = {mode: total / len(loader) for mode, total in totals.items()}
        history.append(epoch_result)
        print(json.dumps({"epoch": epoch + 1} | epoch_result), flush=True)

    checkpoint = {
        "history_adapter": network.first.history_adapter.state_dict(),
        "current_adapter": network.first.current_adapter.state_dict(),
        "training": {"game": "game7", "clean_anchors": len(rows), "epochs": args.epochs,
                     "frozen_parameters": sum(not p.requires_grad for p in network.parameters()),
                     "trainable_parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
                     "loss_history": history}}
    torch.save(checkpoint, args.output)
    print(json.dumps(checkpoint["training"]))


if __name__ == "__main__":
    main()
