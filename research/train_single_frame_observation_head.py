"""Train and evaluate the minimal single-frame observation branch."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from build_tracknet_selector_training_set import heatmap_features, model_input
from evaluate_residual_counterfactual_blend import aurc
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS
from train_evidence_split_stems import heatmaps, wbce


REPORTABLE = {1, 2}


def labels(clip):
    with (clip / "Label.csv").open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class ObservationFrames(Dataset):
    def __init__(self, root, game, cfg):
        self.cfg = cfg
        self.rows = [(path, row) for clip in sorted((root / "Dataset" / game).glob("Clip*"))
                     for path, row in zip(sorted(clip.glob("*.jpg"), key=lambda p: int(p.stem)),
                                          labels(clip))]
        self.visible = np.asarray([int(row["visibility"]) in REPORTABLE for _, row in self.rows])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, row = self.rows[index]
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        image = cv2.resize(image, (self.cfg.width, self.cfg.height)).astype(np.float32) / 255
        visible = int(row["visibility"]) in REPORTABLE
        x = float(row["x-coordinate"] or 0) * self.cfg.width / width
        y = float(row["y-coordinate"] or 0) * self.cfg.height / height
        return (torch.from_numpy(image.transpose(2, 0, 1)),
                torch.tensor((x, y), dtype=torch.float32), torch.tensor(visible))


def initialize_observation(base, observation):
    base_state, state = base.state_dict(), observation.state_dict()
    for name, value in state.items():
        if name == "down_block_1.conv_1.conv.weight":
            value.copy_(base_state[name].reshape(value.shape[0], 5, 3, 3, 3).sum(1))
        elif name.startswith("predictor."):
            value.copy_(base_state[name][-1:])
        else:
            value.copy_(base_state[name])
    observation.load_state_dict(state)


def initialization_error(temporal, observation, cfg, device):
    generator = torch.Generator().manual_seed(0)
    current = torch.rand(1, 3, cfg.height, cfg.width, generator=generator).to(device)
    temporal.eval(), observation.eval()
    with torch.inference_mode():
        expected = temporal.forward(frames=current.repeat(1, 5, 1, 1))[0]
        actual = observation.forward(frames=current)[0]
    return float(torch.max(torch.abs(expected - actual)))


def evaluate(root, game, cfg, temporal, observation, device):
    truth, visible, visibility_classes, raw_scores, observation_scores = [], [], [], [], []
    for clip in sorted((root / "Dataset" / game).glob("Clip*")):
        images = [cv2.imread(str(path)) for path in sorted(clip.glob("*.jpg"), key=lambda p: int(p.stem))]
        rows = labels(clip)
        height, width = images[0].shape[:2]
        median = np.median(np.stack([cv2.resize(image, (cfg.width, cfg.height))
                                     for image in images[::5]]), axis=0).astype(np.float32) / 255
        for start in range(3, len(images), 4):
            indices = list(range(start, min(start + 4, len(images))))
            full = [model_input(cfg, median, images[index - 3:index + 1], images[index])
                    for index in indices]
            current = [cv2.resize(images[index], (cfg.width, cfg.height)).astype(np.float32).transpose(2, 0, 1) / 255
                       for index in indices]
            with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
                full_heatmaps = temporal.forward(frames=torch.from_numpy(np.stack(full)).to(device))[0][
                    :, 0].float().cpu().numpy()
                observation_heatmaps = observation.forward(
                    frames=torch.from_numpy(np.stack(current)).to(device))[0][:, 0].float().cpu().numpy()
            for index, full_heatmap, observation_heatmap in zip(indices, full_heatmaps,
                                                                 observation_heatmaps):
                visibility = int(rows[index]["visibility"])
                peak, argmax = heatmap_features(full_heatmap, width, height)
                obs_peak = float(observation_heatmap.max())
                reportable = visibility in REPORTABLE
                if reportable:
                    xy = (float(rows[index]["x-coordinate"]), float(rows[index]["y-coordinate"]))
                    error = float(np.hypot(argmax[0] - xy[0], argmax[1] - xy[1]))
                else:
                    error = float("inf")
                truth.append(reportable and error <= 10)
                visible.append(reportable)
                visibility_classes.append(visibility)
                raw_scores.append(peak)
                observation_scores.append(obs_peak)
    truth = np.asarray(truth, dtype=int)
    visible = np.asarray(visible, dtype=int)
    visibility_classes = np.asarray(visibility_classes)
    raw = np.asarray(raw_scores)
    observation_score = np.asarray(observation_scores)
    primary = raw + (observation_score - raw) * (1 - raw)
    minimum = np.minimum(raw, observation_score)
    return {"samples": len(truth), "safe": int(truth.sum()), "reportable": int(visible.sum()),
            "raw": {"aurc": aurc(truth, raw),
                    "visibility_roc_auc": float(roc_auc_score(visible, raw))},
            "observation": {"aurc": aurc(truth, observation_score),
                            "visibility_roc_auc": float(roc_auc_score(visible, observation_score))},
            "primary_residual": {"aurc": aurc(truth, primary),
                                 "delta": aurc(truth, primary) - aurc(truth, raw)},
            "minimum": {"aurc": aurc(truth, minimum),
                        "delta": aurc(truth, minimum) - aurc(truth, raw)},
            "by_visibility_class": {
                str(value): {"samples": int(np.sum(visibility_classes == value)),
                             "safe": int(truth[visibility_classes == value].sum()),
                             "raw_peak_mean": float(raw[visibility_classes == value].mean()),
                             "observation_peak_mean": float(
                                 observation_score[visibility_classes == value].mean()),
                             "raw_above_0_5": int(np.sum(raw[visibility_classes == value] >= .5)),
                             "observation_above_0_5": int(np.sum(
                                 observation_score[visibility_classes == value] >= .5))}
                for value in np.unique(visibility_classes)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    sys.path.insert(0, str(OFFICIAL))
    import model
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    temporal = MODELS.build(cfg.model).to(device).eval()
    temporal.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"])
    observation = model.TrackNet(in_dim=3, out_dim=1, mixup=False, last_only=True).to(device)
    initialize_observation(temporal, observation)
    init_error = initialization_error(temporal, observation, cfg, device)
    if init_error > 1e-4:
        raise AssertionError(f"single-frame initialization is not equivalent: {init_error}")
    print(json.dumps({"initialization_max_abs_error": init_error}), flush=True)

    dataset = ObservationFrames(args.root, "game7", cfg)
    counts = np.bincount(dataset.visible.astype(int), minlength=2)
    sample_weights = np.asarray([1 / counts[int(value)] for value in dataset.visible])
    if args.evaluation_only:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        observation.load_state_dict(checkpoint["state_dict"])
        history = checkpoint["training_loss"]
    else:
        sampler = WeightedRandomSampler(sample_weights, len(dataset), replacement=True,
                                        generator=torch.Generator().manual_seed(0))
        loader = DataLoader(dataset, batch_size=2, sampler=sampler, num_workers=0,
                            pin_memory=device == "cuda")
        optimizer = torch.optim.Adam(observation.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
        history = []
        observation.train()
        for epoch in range(3):
            total = 0.0
            for frames, coords, is_visible in loader:
                frames, coords = frames.to(device), coords.to(device)
                is_visible = is_visible.to(device).float()
                target = heatmaps(coords, cfg.height, cfg.width) * is_visible[:, None, None, None]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    prediction = observation.forward(frames=frames)[0]
                prediction = prediction.float()
                peak = prediction.flatten(1).amax(1).clamp(1e-7, 1 - 1e-7)
                visibility_loss = -(is_visible * peak.log()
                                    + (1 - is_visible) * (1 - peak).log()).mean()
                loss = wbce(prediction, target) + .25 * visibility_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite observation-head loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(observation.parameters(), 1)
                scaler.step(optimizer)
                scaler.update()
                total += float(loss.detach())
            history.append(total / len(loader))
            print(json.dumps({"epoch": epoch + 1, "loss": history[-1]}), flush=True)
        observation.eval()
        torch.save({"state_dict": observation.state_dict(), "training_loss": history,
                    "visibility_counts": counts.tolist()}, args.checkpoint)
    result = {"protocol": "SINGLE_FRAME_OBSERVATION_HEAD_FREEZE_2026-09-27.json",
              "device": device, "train_frames": len(dataset),
              "initialization_max_abs_error": init_error,
              "train_visibility_counts": counts.tolist(), "loss_history": history,
              "game7": evaluate(args.root, "game7", cfg, temporal, observation, device),
              "game9": evaluate(args.root, "game9", cfg, temporal, observation, device)}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
