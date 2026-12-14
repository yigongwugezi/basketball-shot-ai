"""Fixed tiny visual verifier probe, train match7, validate match10 (public data)."""

import csv
import hashlib
import json
import random
from functools import lru_cache
from math import dist
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


ROOT = Path("local/research/WASB_BADMINTON_DEV_20261003")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def category(pred, gt):
    if gt is None:
        return "fp2" if pred is not None else "tn"
    if pred is None:
        return "fn"
    return "tp" if dist(pred, gt) < 4 else "fp1"


def f1(rows):
    from collections import Counter
    c = Counter(category(pred, gt) for pred, gt in rows)
    tp, fp, fn = c["tp"], c["fp1"] + c["fp2"], c["fn"]
    return 2 * tp / (2 * tp + fp + fn), dict(c)


@lru_cache(maxsize=48)
def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def crop(image, xy):
    x, y = (round(v) for v in xy)
    image = cv2.copyMakeBorder(image, 16, 16, 16, 16, cv2.BORDER_REFLECT_101)
    x, y = x + 16, y + 16
    return image[y-16:y+17, x-16:x+17]


def source(match):
    base = ROOT / "datasets/badminton" / f"match{match}"
    high = json.loads((ROOT / f"match{match}_full_thr05_predictions.json").read_text())
    low = json.loads((ROOT / f"match{match}_full_thr03_predictions.json").read_text())
    assert len(high) == len(low)
    features, labels, rows = [], [], []
    offset = 0
    for label_file in sorted((base / "csv").glob("*_ball.csv")):
        clip = label_file.name.removesuffix("_ball.csv")
        n = len(list(csv.DictReader(label_file.open(encoding="utf-8-sig")))) // 3 * 3
        for i in range(n):
            a, b = high[offset + i], low[offset + i]
            assert a["gt_xy"] == b["gt_xy"]
            if b["pred_xy"] is None:
                continue
            path = base / "frame" / clip
            images = [read_gray(path / f"{j:05d}.png") for j in
                      (max(0, i - 1), i, min(n - 1, i + 1))]
            patch = np.stack([crop(img, b["pred_xy"]) for img in images])
            assert patch.shape == (3, 33, 33)
            features.append(patch)
            labels.append(category(b["pred_xy"], b["gt_xy"]) == "tp")
            rows.append((offset + i, a, b))
        offset += n
    assert offset == len(high)
    return np.stack(features), np.asarray(labels, dtype=np.float32), rows, high, low


class PatchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


train_x, train_y, train_rows, train_high, train_low = source(7)
val_x, val_y, val_rows, val_high, val_low = source(10)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = PatchNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
    [(len(train_y) - train_y.sum()) / train_y.sum()], device=device))
x = torch.from_numpy(train_x).float().div_(255)
y = torch.from_numpy(train_y).to(device)
for epoch in range(10):
    model.train()
    order = torch.randperm(len(x))
    for idx in order.split(128):
        logits = model(x[idx].to(device))
        loss = loss_fn(logits, y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("epoch", epoch + 1, "last_batch_loss", round(loss.item(), 5), flush=True)


def predict(features):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for chunk in torch.from_numpy(features).float().div_(255).split(128):
            probabilities.extend(torch.sigmoid(model(chunk.to(device))).cpu().tolist())
    return probabilities


train_p = predict(train_x)
val_p = predict(val_x)


def evaluate(high, low, indexed, probabilities, threshold):
    out = [row["pred_xy"] for row in high]
    accepted = {"tp": 0, "fp1": 0, "fp2": 0}
    for (i, a, b), p in zip(indexed, probabilities):
        if a["pred_xy"] is None and p >= threshold:
            out[i] = b["pred_xy"]
            accepted[category(out[i], a["gt_xy"])] += 1
    score, counts = f1((point, row["gt_xy"]) for point, row in zip(out, high))
    return {"f1": score, "counts": counts, "accepted_weak": accepted}


weak_train = [p for (i, a, b), p in zip(train_rows, train_p) if a["pred_xy"] is None]
thresholds = [1.1, 0] + sorted(set(weak_train))
chosen = max(thresholds, key=lambda t: (evaluate(train_high, train_low, train_rows, train_p, t)["f1"], t))
result = {
    "protocol": "Public badminton match7 all .3 candidate crops train fixed 10-epoch 3-frame 33px CNN, balanced BCE, seed42. Choose one weak-candidate probability threshold by full-match F1 on match7; freeze match10. Keep .5 existing points. Original-label 4px Step3; comparison score gate threshold 2.3423688. Source-level internal validation, match10 summary previously observed.",
    "seed": SEED, "chosen_probability_threshold": chosen,
    "train_candidates": len(train_y), "train_positive": int(train_y.sum()),
    "val_candidates": len(val_y), "val_positive": int(val_y.sum()),
    "matches": {},
}
for match, high, low, rows, p in ((7, train_high, train_low, train_rows, train_p),
                                  (10, val_high, val_low, val_rows, val_p)):
    baseline_high = f1((r["pred_xy"], r["gt_xy"]) for r in high)
    baseline_low = f1((r["pred_xy"], r["gt_xy"]) for r in low)
    score_pred = [b["pred_xy"] if a["pred_xy"] is None and b["pred_xy"] is not None
                  and b["pred_score"] >= 2.3423688 else a["pred_xy"] for a, b in zip(high, low)]
    baseline_score = f1((pt, row["gt_xy"]) for pt, row in zip(score_pred, high))
    result["matches"][str(match)] = {
        "high": baseline_high[0], "low": baseline_low[0], "score_gate": baseline_score[0],
        "patch_verifier": evaluate(high, low, rows, p, chosen),
    }
    print(match, result["matches"][str(match)], flush=True)

out = ROOT / "patch_verifier_match7_to_match10.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
weights = ROOT / "patch_verifier_match7_seed42.pt"
torch.save(model.state_dict(), weights)
print(out, weights)
