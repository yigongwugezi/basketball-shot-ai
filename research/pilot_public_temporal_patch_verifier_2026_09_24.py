"""Frozen 3-frame visual verifier; train on public matches, test held-out hit frames."""

import csv
import io
import json
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
CACHE = ROOT / "public_temporal_patch_verifier_25px.npz"
OUT = HERE / "public_temporal_patch_verifier_pilot_2026-09-24.json"
RESOLUTION = {r["video"]: r["resolution"] for group in json.loads(
    (HERE / "public_badminton_hit_video_alignment_2026-09-24.json").read_text()
).values() for r in group}


def csv_rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def build_cache():
    image_rows, metadata = [], []
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
            names = set(archive.namelist())
            for ball_path in sorted(p for p in names if "/ball_trajectory/" in p and p.endswith("_ball.csv")):
                match, suffix = ball_path.split("/ball_trajectory/")
                stem = suffix.removesuffix("_ball.csv")
                video = f"{match}/rally_video/{stem}.mp4"
                hit_path = f"{match}/player_hit/{stem}.mp4_player_hit.csv"
                pred_path = ROOT / "video_qa" / match / f"{stem}_balltrack.json"
                if video not in RESOLUTION or hit_path not in names or not pred_path.exists():
                    continue
                width, height = RESOLUTION[video]
                labels = {int(r["Frame"]): r for r in csv_rows(archive, ball_path)}
                hits = {int(r["frame"]) for r in csv_rows(archive, hit_path) if int(r["player_hit"]) > 0}
                pred = json.loads(pred_path.read_text())["predictions"]
                targets = {f: p for f, p in enumerate(pred) if f in labels and p["x"] is not None}
                if not targets:
                    continue
                with tempfile.TemporaryDirectory() as temp:
                    source = Path(temp) / "rally.mp4"
                    source.write_bytes(archive.read(video))
                    cap = cv2.VideoCapture(str(source))
                    ok, current = cap.read()
                    if not ok:
                        raise RuntimeError(video)
                    prev = current
                    frame = 0
                    while True:
                        ok, next_image = cap.read()
                        if not ok:
                            next_image = current
                        if frame in targets:
                            p = targets[frame]
                            x, y = p["x"] * width / 1920, p["y"] * height / 1080
                            patch = np.concatenate([cv2.getRectSubPix(im, (25, 25), (x, y))
                                                    for im in (prev, current, next_image)], axis=2)
                            label = labels[frame]
                            visible = int(label["Visibility"]) == 1
                            correct = visible and np.hypot(x - float(label["X"]), y - float(label["Y"])) <= 10
                            image_rows.append(patch.transpose(2, 0, 1))
                            metadata.append({"match": match, "video": video, "frame": frame,
                                             "hit": frame in hits, "correct": bool(correct),
                                             "heatmap": float(p["heatmap_max"])})
                        if not ok:
                            break
                        prev, current = current, next_image
                        frame += 1
                    cap.release()
    np.savez_compressed(CACHE, images=np.array(image_rows, dtype=np.uint8),
                        metadata=np.array([json.dumps(m) for m in metadata]))
    return np.array(image_rows, dtype=np.uint8), metadata


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(9, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                   nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                   nn.Flatten(), nn.Linear(32 * 6 * 6, 32), nn.ReLU())
        self.head = nn.Linear(33, 1)

    def forward(self, image, confidence):
        return self.head(torch.cat((self.image(image), confidence), dim=1)).squeeze(1)


if CACHE.exists():
    data = np.load(CACHE)
    images = data["images"]
    rows = [json.loads(s) for s in data["metadata"]]
else:
    images, rows = build_cache()

torch.set_num_threads(4)
X = torch.from_numpy(images.copy()).float().div_(255)
H = torch.tensor([[r["heatmap"]] for r in rows], dtype=torch.float32)
Y = torch.tensor([r["correct"] for r in rows], dtype=torch.float32)
matches = sorted({r["match"] for r in rows})
result = {"protocol": "three original-resolution 25px BGR patches centered on frozen BallTrack report; CNN 2 conv blocks, 5 epochs Adam 1e-3 seed 42; train all labeled frames from other 3 matches, test only GT-hit reported frames of held-out match; same 50/75% per-match coverage; four previously observed matches exploratory",
          "cache_rows": len(rows), "matches": {}}

for heldout in matches:
    train = np.array([i for i, r in enumerate(rows) if r["match"] != heldout])
    test = np.array([i for i, r in enumerate(rows) if r["match"] == heldout and r["hit"]])
    torch.manual_seed(42)
    model = Verifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(5):
        model.train()
        order = train[torch.randperm(len(train)).numpy()]
        for batch in np.array_split(order, max(1, (len(order) + 63) // 64)):
            loss = nn.functional.binary_cross_entropy_with_logits(model(X[batch], H[batch]), Y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = model(X[test], H[test]).numpy()
    report = {"train_reported_frames": len(train), "heldout_reported_hit_frames": len(test),
              "correct_at_full": int(Y[test].sum()), "selection": {}}
    for fraction in (.5, .75):
        k = round(len(test) * fraction)
        report["selection"][str(fraction)] = {}
        for name, values in (("heatmap", H[test, 0].numpy()), ("temporal_patch_cnn", scores)):
            rank = sorted(range(len(test)), key=lambda j: (-float(values[j]), rows[test[j]]["video"], rows[test[j]]["frame"]))[:k]
            report["selection"][str(fraction)][name] = {"accepted": k, "correct": int(Y[test[rank]].sum())}
    result["matches"][heldout] = report
for fraction in (.5, .75):
    result[str(fraction)] = {name: {"accepted": sum(v["selection"][str(fraction)][name]["accepted"] for v in result["matches"].values()),
                                      "correct": sum(v["selection"][str(fraction)][name]["correct"] for v in result["matches"].values())}
                             for name in ("heatmap", "temporal_patch_cnn")}
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
