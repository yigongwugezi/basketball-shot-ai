"""Frozen minimal observed/propagated/unknown spatial evidence experiment."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from evaluate_residual_counterfactual_blend import aurc


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
CACHE = ROOT / "tracknetv2_cross_source_patch_cache_all.npz"
OUTPUT = HERE / "tristate_spatial_evidence_2026-09-28.json"


class Branch(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 6 * 6, 32), nn.ReLU(),
        )

    def forward(self, images):
        return self.layers(images)


class TriState(nn.Module):
    def __init__(self):
        super().__init__()
        self.current = Branch(3)
        self.temporal = Branch(6)
        self.classifier = nn.Linear(64, 3)

    def forward(self, images):
        current = self.current(images[:, 3:6])
        temporal = self.temporal(torch.cat((images[:, :3], images[:, 6:]), 1))
        return self.classifier(torch.cat((current, temporal), 1))


class FactorizedBinary(nn.Module):
    def __init__(self):
        super().__init__()
        self.current = Branch(3)
        self.temporal = Branch(6)
        self.classifier = nn.Linear(64, 1)

    def forward(self, images):
        current = self.current(images[:, 3:6])
        temporal = self.temporal(torch.cat((images[:, :3], images[:, 6:]), 1))
        return self.classifier(torch.cat((current, temporal), 1)).squeeze(1)


class Unfactorized(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(9, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 6 * 6, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, images):
        return self.layers(images).squeeze(1)


class UnfactorizedWide(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(9, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 6 * 6, 68), nn.ReLU(), nn.Linear(68, 1),
        )

    def forward(self, images):
        return self.layers(images).squeeze(1)


class CurrentOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 6 * 6, 69), nn.ReLU(), nn.Linear(69, 1),
        )

    def forward(self, images):
        return self.layers(images[:, 3:6]).squeeze(1)


def mask_current(images):
    masked = images.clone()
    current = masked[:, 3:6]
    border = torch.cat((current[:, :, 0, :], current[:, :, -1, :],
                        current[:, :, 1:-1, 0], current[:, :, 1:-1, -1]), 2)
    fill = border.median(2).values[:, :, None, None]
    current[:, :, 9:16, 9:16] = fill
    return masked


def train_binary(network, images, labels, device, seed=42):
    network = network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    for _ in range(5):
        for ids in torch.randperm(len(labels)).split(64):
            loss = nn.functional.binary_cross_entropy_with_logits(
                network(images[ids].to(device)), labels[ids].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return network.eval()


def train_unfactorized(images, labels, device, seed=42):
    torch.manual_seed(seed)
    network = Unfactorized().to(device)
    return train_binary(network, images, labels, device, seed)


def train_factorized_binary(images, labels, device, seed=42):
    torch.manual_seed(seed)
    network = FactorizedBinary().to(device)
    return train_binary(network, images, labels, device, seed)


def train_unfactorized_wide(images, labels, device, seed=42):
    torch.manual_seed(seed)
    network = UnfactorizedWide().to(device)
    return train_binary(network, images, labels, device, seed)


def train_tristate(images, labels, device, seed=42):
    torch.manual_seed(seed)
    network = TriState().to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    positives = torch.nonzero(labels == 1, as_tuple=False).flatten()
    augmented_images = torch.cat((images, mask_current(images[positives])))
    augmented_labels = torch.cat((labels.long().mul(-2).add(2),
                                  torch.ones(len(positives), dtype=torch.long)))
    assert torch.bincount(augmented_labels, minlength=3).tolist() == [2844, 2844, 5688]
    weights = 1 / torch.bincount(augmented_labels)[augmented_labels]
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(augmented_labels),
                                                     generator=generator)
    for _ in range(5):
        for ids in torch.tensor(list(sampler)).split(64):
            loss = nn.functional.cross_entropy(network(augmented_images[ids].to(device)),
                                               augmented_labels[ids].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return network.eval()


def predict(network, images, device, tristate=False):
    outputs = []
    with torch.inference_mode():
        for batch in images.split(256):
            value = network(batch.to(device))
            outputs.append((value.softmax(1) if tristate else value.sigmoid()).cpu())
    return torch.cat(outputs).numpy()


def metrics(truth, scores):
    return {"aurc": aurc(truth, scores),
            "roc_auc": float(roc_auc_score(truth, scores))}


def main():
    torch.set_num_threads(4)
    data = np.load(CACHE)
    train_images = torch.from_numpy(data["train_images"].copy()).float().div_(255)
    train_labels = torch.from_numpy(data["train_labels"].astype(np.float32))
    test_images = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    baseline = predict(train_unfactorized(train_images, train_labels, device),
                       test_images, device)
    probabilities = predict(train_tristate(train_images, train_labels, device),
                            test_images, device, True)
    scores = {"unfactorized": baseline,
              "observed": probabilities[:, 0],
              "supported": 1 - probabilities[:, 2]}
    result = {"protocol": "TRISTATE_SPATIAL_EVIDENCE_FREEZE_2026-09-28.json",
              "device": device, "train_samples": len(train_labels),
              "train_sources": len(set(data["train_sources"])),
              "test_samples": len(rows), "matches": {}}
    deltas = []
    for match in sorted({row["match"] for row in rows}):
        ids = np.asarray([i for i, row in enumerate(rows) if row["match"] == match])
        truth = np.asarray([rows[i]["correct"] for i in ids], dtype=int)
        item = {name: metrics(truth, values[ids]) for name, values in scores.items()}
        item["observed_delta"] = item["observed"]["aurc"] - item["unfactorized"]["aurc"]
        deltas.append(item["observed_delta"])
        result["matches"][match] = item
    result["macro"] = {
        name: {metric: float(np.mean([result["matches"][match][name][metric]
                                      for match in result["matches"]]))
               for metric in ("aurc", "roc_auc")}
        for name in scores}
    result["macro"]["observed_delta"] = float(np.mean(deltas))
    result["macro"]["observed_matches_improved"] = f"{sum(delta < 0 for delta in deltas)}/4"
    result["decision"] = ("GO" if result["macro"]["observed_delta"] < 0
                           and sum(delta < 0 for delta in deltas) >= 3 else "NO_GO")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
