#!/usr/bin/env python3
"""Minimal CPU domain adaptation of the official basketball WASB checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
WASB = Path(r"local/data/model_zoo/P-EYE-01/WASB-SBDT")
DATA = ROOT / "datasets" / "processed" / "yolo_release_ball_v2"
OUT = Path(r"local/data/models/wasb_phone_domain_v0")
SOURCE_WEIGHT = WASB / "pretrained_weights" / "wasb_basketball_best.pth.tar"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WASB / "src"))

def build_model(*args, **kwargs):
    from models import build_model
    return build_model(*args, **kwargs)

def gen_binary_map(*args, **kwargs):
    from utils import gen_binary_map
    return gen_binary_map(*args, **kwargs)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocess_fit(frame: np.ndarray) -> tuple[torch.Tensor, np.ndarray, float, float]:
    """Fit the complete frame into 512x288; portrait inputs must not be cropped."""
    height, width = frame.shape[:2]
    scale = min(512 / width, 288 / height)
    resized = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
    left, top = (512 - resized.shape[1]) // 2, (288 - resized.shape[0]) // 2
    canvas = np.zeros((288, 512, 3), dtype=np.uint8)
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
    tensor = (tensor - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    # Integer resize dimensions can differ slightly from the nominal scale.
    return tensor, np.array([resized.shape[1] / width, resized.shape[0] / height], dtype=np.float32), float(left), float(top)


def samples(split: str) -> list[list[Path]]:
    images = sorted((DATA / split / "images").glob("*.jpg"))
    groups: dict[str, list[Path]] = {}
    for path in images:
        groups.setdefault(path.stem.rsplit("__", 1)[0], []).append(path)
    result = []
    for paths in groups.values():
        paths.sort(key=lambda path: int(path.stem.rsplit("__", 1)[1]))
        for index in range(1, len(paths) - 1):
            frame_ids = [int(path.stem.rsplit("__", 1)[1]) for path in paths[index - 1:index + 2]]
            if frame_ids[1] - frame_ids[0] == frame_ids[2] - frame_ids[1] == 1:
                result.append(paths[index - 1:index + 2])
    return result


class Triplets(Dataset):
    def __init__(self, split: str):
        self.rows = samples(split)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        frames = [cv2.imread(str(path)) for path in self.rows[index]]
        prepared = [preprocess_fit(frame) for frame in frames]
        tensors = [item[0] for item in prepared]
        targets, visible_xy, visibility = [], [], []
        for path, frame, (_, scale, left, top) in zip(self.rows[index], frames, prepared):
            label_path = path.parents[1] / "labels" / f"{path.stem}.txt"
            label = label_path.read_text(encoding="utf-8").strip()
            if not label:
                targets.append(gen_binary_map((512, 288), (-1, -1), 2.5))
                visible_xy.append([-1.0, -1.0])
                visibility.append(False)
                continue
            _, cx, cy, _, _ = map(float, label.split())
            point = np.array([cx * frame.shape[1], cy * frame.shape[0]], dtype=np.float32) * scale + [left, top]
            targets.append(gen_binary_map((512, 288), point.astype(np.int32), 2.5))
            visible_xy.append(point.tolist())
            visibility.append(True)
        return torch.cat(tensors), torch.from_numpy(np.stack(targets)), {
            "xy": torch.tensor(visible_xy), "visible": torch.tensor(visibility),
            "scale": torch.from_numpy(np.stack([item[1] for item in prepared])),
            "frame_key": str(self.rows[index][1]),
        }


def quality_focal_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    prediction = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    return -(
        torch.abs(prediction - targets).square()
        * ((1 - targets) * torch.log(1 - prediction) + targets * torch.log(prediction))
    ).mean()


def metrics(model: torch.nn.Module, loader: DataLoader) -> dict:
    rows = []
    model.eval()
    with torch.inference_mode():
        for images, _, labels in loader:
            heatmaps = torch.sigmoid(model(images)[0]).cpu()
            for batch in range(len(images)):
                # Center-output protocol: one observation per unique center frame,
                # not three overlapping outputs counted as independent frames.
                for channel in (1,):
                    heatmap = heatmaps[batch, channel]
                    confidence = float(heatmap.max())
                    target = labels["xy"][batch, channel]
                    visible = bool(labels["visible"][batch, channel])
                    if visible:
                        peak = torch.nonzero(heatmap == heatmap.max(), as_tuple=False)[0].flip(0).float()
                        distance = float(torch.linalg.vector_norm((peak - target) / labels["scale"][batch, channel]))
                    else:
                        distance = None
                    rows.append((visible, confidence, distance))
    tp = sum(visible and confidence >= 0.5 and distance <= 16 for visible, confidence, distance in rows)
    fp = sum(confidence >= 0.5 and (not visible or distance > 16) for visible, confidence, distance in rows)
    fn = sum(visible and not (confidence >= 0.5 and distance <= 16) for visible, confidence, distance in rows)
    tn = sum(not visible and confidence < 0.5 for visible, confidence, _ in rows)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "frame_evaluations": len(rows), "visible": sum(row[0] for row in rows),
        "protocol": "unique center frames; distance in original image pixels; explicit label visibility",
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1_at_official_confidence_0_5_and_16px": 2 * precision * recall / max(precision + recall, 1e-12),
        "accuracy": (tp + tn) / max(len(rows), 1),
        "localized_within_16px_regardless_confidence": sum(v and d <= 16 for v, _, d in rows),
        "negative_frames_below_0_5": tn,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--freeze-bn-stats", action="store_true",
                        help="Keep pretrained BatchNorm running statistics; affine parameters still train")
    args = parser.parse_args()
    out = args.output
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    train, val = Triplets("train"), Triplets("val")
    assert len(train) == 261 and len(val) == 58, (len(train), len(val))
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    cfg_model = OmegaConf.load(WASB / "src" / "configs" / "model" / "wasb.yaml")
    model = build_model(OmegaConf.create({"model": cfg_model}))
    checkpoint = torch.load(SOURCE_WEIGHT, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "RUNNING", "purpose": "CPU phone-domain adaptation experiment",
        "official_source": "nttcom/WASB-SBDT BMVC 2023", "source_weight": str(SOURCE_WEIGHT),
        "source_weight_sha256": sha256(SOURCE_WEIGHT), "device": "cpu", "seed": 0,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "optimizer": "Adam", "loss": "official-form quality focal loss beta=2 with binary d=2.5 maps",
        "train_triplets": len(train), "validation_triplets": len(val),
        "validation_selection": "maximum F1 at fixed confidence 0.5 and 16 original-image pixels; ties preserve earlier epoch",
        "validation_protocol": "58 unique center frames; 4 clip endpoints excluded; no overlapping channel duplication",
        "clean25_training_use": False,
        "dataset_metadata_sha256": sha256(DATA / "metadata.csv"),
        "training_script_sha256": sha256(Path(__file__)),
        "preprocessing": "complete-frame fit into 512x288; RGB ImageNet normalization",
        "training_scope": "full-network fine-tune, existing 9 train clips / 2 validation clips; development only",
        "batchnorm_statistics": "frozen_official" if args.freeze_bn_stats else "updated_during_training",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    history = [{"epoch": 0, "validation": metrics(model, val_loader)}]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_score = history[0]["validation"]["f1_at_official_confidence_0_5_and_16px"]
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0}, out / "best.pth.tar")
    manifest.update({"history": history, "best_score": best_score, "completed_epochs": 0})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(history[-1]), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        if args.freeze_bn_stats:
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()
        epoch_started = time.monotonic()
        for step, (images, targets, _) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = quality_focal_loss(model(images)[0], targets)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
            if step % 25 == 0 or step == len(train_loader):
                print(json.dumps({"epoch": epoch, "step": step, "steps": len(train_loader),
                                  "mean_train_loss": sum(losses) / len(losses),
                                  "elapsed_s": round(time.monotonic() - epoch_started, 1)}), flush=True)
        validation = metrics(model, val_loader)
        row = {"epoch": epoch, "train_loss": sum(losses) / len(losses), "validation": validation}
        history.append(row); print(json.dumps(row), flush=True)
        score = validation["f1_at_official_confidence_0_5_and_16px"]
        if score > best_score:
            best_score = score
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, out / "best.pth.tar")
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, out / "last.pth.tar")
        manifest.update({"history": history, "best_score": best_score, "completed_epochs": epoch})
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    manifest.update({"status": "COMPLETE", "history": history, "best_score": best_score})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "best_score": best_score}), flush=True)


if __name__ == "__main__":
    main()
