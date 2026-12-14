"""Train a fixed patch verifier on TrackNetV2; test V3 reports on separate public matches."""

import csv
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


HERE = Path(__file__).parent
TRAIN_ROOT = Path(r"local/data/public_data/downloads/Shuttlecock-Trajectory-Dataset")
TEST_ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
CACHE = TEST_ROOT / "tracknetv2_cross_source_patch_cache.npz"
TRAIN_CACHE = TEST_ROOT / "tracknetv2_train_patch_cache.npz"
OUT = HERE / "public_cross_source_visual_reportability_pilot_2026-09-24.json"
MATCHES = [
    ("am_singles", "match_china2", "singles0"),
    ("am_singles", "match_yewtee", "singles0"),
    ("am_doubles", "match_china", "doubles0"),
    ("am_doubles", "match_clementi", "doubles0"),
]
if "--all" in sys.argv:
    CACHE = TEST_ROOT / "tracknetv2_cross_source_patch_cache_all.npz"
    OUT = HERE / "public_cross_source_visual_reportability_all_2026-09-24.json"
    MATCHES = []
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(TEST_ROOT / f"{domain}.zip") as archive:
            for name in sorted(n for n in archive.namelist() if "/player_hit/" in n and n.endswith(".csv")):
                prefix, filename = name.split("/player_hit/")
                hits = [row for row in csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig")))
                        if int(row["player_hit"]) > 0]
                if hits:
                    MATCHES.append((domain, prefix.split("/")[1], filename.removesuffix(".mp4_player_hit.csv")))
    assert len(MATCHES) == 18


def patches(video, centers):
    """Return three-frame patches for candidate centers indexed by video frame."""
    cap = cv2.VideoCapture(str(video))
    ok, current = cap.read()
    if not ok:
        raise RuntimeError(video)
    prev = current
    frame = 0
    while True:
        ok, next_image = cap.read()
        if not ok:
            next_image = current
        if frame in centers:
            for x, y, payload in centers[frame]:
                patch = np.concatenate([cv2.getRectSubPix(im, (25, 25), (x, y))
                                        for im in (prev, current, next_image)], axis=2)
                yield patch.transpose(2, 0, 1), payload
        if not ok:
            break
        prev, current = current, next_image
        frame += 1
    cap.release()


def build_train_cache():
    rng = np.random.default_rng(42)
    train_images, train_labels, train_sources = [], [], []
    for split in ("Amateur", "Professional"):
        for folder in sorted((TRAIN_ROOT / split).glob("match*")):
            video = sorted((folder / "video").glob("*.mp4"))[0]
            label_file = folder / "csv" / (video.stem + "_ball.csv")
            labels = list(csv.DictReader(label_file.open(encoding="utf-8-sig", newline="")))
            candidates = {}
            used = 0
            for frame, row in enumerate(labels):
                if frame % 3 or row["Visibility"] != "1" or used >= 120:
                    continue
                used += 1
                gx, gy = float(row["X"]), float(row["Y"])
                theta = rng.uniform(0, 2 * np.pi)
                close = (gx + rng.uniform(0, 5) * np.cos(theta), gy + rng.uniform(0, 5) * np.sin(theta))
                theta = rng.uniform(0, 2 * np.pi)
                hard = (gx + rng.uniform(15, 60) * np.cos(theta), gy + rng.uniform(15, 60) * np.sin(theta))
                random = (rng.uniform(20, 1260), rng.uniform(20, 700))
                candidates[frame] = [(*close, 1), (*hard, 0), (*random, 0)]
            for image, label in patches(video, candidates):
                train_images.append(image)
                train_labels.append(label)
                train_sources.append(f"{split}/{folder.name}")
    np.savez_compressed(TRAIN_CACHE, images=np.asarray(train_images, dtype=np.uint8),
                        labels=np.asarray(train_labels, dtype=np.uint8),
                        sources=np.asarray(train_sources))
    return train_images, train_labels, train_sources


def build_cache():
    if TRAIN_CACHE.exists():
        train_data = np.load(TRAIN_CACHE)
        train_images = train_data["images"]
        train_labels = train_data["labels"]
        train_sources = train_data["sources"]
    else:
        train_images, train_labels, train_sources = build_train_cache()
    test_images, test_rows = [], []
    for domain, match, stem in MATCHES:
        with zipfile.ZipFile(TEST_ROOT / f"{domain}.zip") as archive:
            prefix = f"{domain}/{match}"
            truth = {int(row["Frame"]): row for row in csv.DictReader(io.StringIO(
                archive.read(f"{prefix}/ball_trajectory/{stem}_ball.csv").decode("utf-8-sig")))}
            hits = {int(row["frame"]) for row in csv.DictReader(io.StringIO(
                archive.read(f"{prefix}/player_hit/{stem}.mp4_player_hit.csv").decode("utf-8-sig")))
                if int(row["player_hit"]) > 0}
        v3 = list(csv.DictReader((TEST_ROOT / "tracknetv3_eval" / match / f"{stem}_ball.csv").open()))
        raw_path = TEST_ROOT / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv"
        if not raw_path.exists():
            raw_path = TEST_ROOT / "tracknetv3_eval" / match / f"{stem}_raw_ball.csv"
        raw = list(csv.DictReader(raw_path.open()))
        assert all(int(v3[frame]["Frame"]) == frame for frame in truth)
        # Official raw output has padded tail rows with repeated frame IDs; labeled rows stay aligned.
        assert all(int(raw[frame]["Frame"]) == frame for frame in truth)
        candidates = {}
        for frame, row in enumerate(v3):
            if frame not in truth or int(row["Visibility"]) != 1:
                continue
            x, y = float(row["X"]), float(row["Y"])
            gt = truth[frame]
            correct = int(gt["Visibility"]) == 1 and math.hypot(x - float(gt["X"]), y - float(gt["Y"])) <= 10
            payload = {"match": match, "frame": frame, "hit": frame in hits, "correct": bool(correct),
                       "raw_report": raw[frame]["Visibility"] == "1"}
            candidates[frame] = [(x, y, payload)]
        video = TEST_ROOT / "tracknetv3_eval" / match / f"{stem}.mp4"
        for image, row in patches(video, candidates):
            test_images.append(image)
            test_rows.append(row)
    np.savez_compressed(CACHE, train_images=np.asarray(train_images, dtype=np.uint8),
                        train_labels=np.asarray(train_labels, dtype=np.uint8),
                        train_sources=np.asarray(train_sources),
                        test_images=np.asarray(test_images, dtype=np.uint8),
                        test_rows=np.asarray([json.dumps(row) for row in test_rows]))
    return train_images, train_labels, train_sources, test_images, test_rows


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(9, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                    nn.Flatten(), nn.Linear(32 * 6 * 6, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, images):
        return self.layers(images).squeeze(1)


if "--prepare-train" in sys.argv:
    images, labels, sources = build_train_cache()
    print(json.dumps({"train_samples": len(labels), "train_matches": len(set(sources)),
                      "train_cache": str(TRAIN_CACHE)}))
    sys.exit()

if CACHE.exists():
    data = np.load(CACHE)
    train_images = data["train_images"]
    train_labels = data["train_labels"]
    train_sources = data["train_sources"]
    test_images = data["test_images"]
    test_rows = [json.loads(row) for row in data["test_rows"]]
else:
    train_images, train_labels, train_sources, test_images, test_rows = build_cache()

torch.set_num_threads(4)
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Verifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
X = torch.from_numpy(np.asarray(train_images)).float().div_(255)
Y = torch.from_numpy(np.asarray(train_labels, dtype=np.float32))
for epoch in range(5):
    model.train()
    order = torch.randperm(len(X))
    for batch in order.split(64):
        logits = model(X[batch].to(device))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, Y[batch].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
model.eval()
with torch.no_grad():
    scores = np.concatenate([model(torch.from_numpy(batch).float().div_(255).to(device)).cpu().numpy()
                             for batch in np.array_split(np.asarray(test_images),
                                                         max(1, (len(test_images) + 127) // 128))])


def auc(labels, values):
    positives = [value for label, value in zip(labels, values) if label]
    negatives = [value for label, value in zip(labels, values) if not label]
    if not positives or not negatives:
        return None
    return float(sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
                 / (len(positives) * len(negatives)))


result = {
    "protocol": f"Train one 25px three-frame image-only CNN, 5 epochs, seed 42, on first rally of each of 26 public TrackNetV2 train matches; GT-visible center ±5px positives, 15–60px offset and random negatives; no kwyoke train/tuning; test official TrackNetV3 reported candidates on {len(MATCHES)} kwyoke rallies, separately all frames and hit frames",
    "train_samples": len(train_labels),
    "train_matches": len(set(train_sources)),
    "test_reported_candidates": len(test_rows),
    "matches": {},
}
for match in sorted({row["match"] for row in test_rows}):
    result["matches"][match] = {}
    for subset in ("all", "hits", "inpaint_only"):
        indices = [i for i, row in enumerate(test_rows) if row["match"] == match
                   and (subset == "all" or subset == "hits" and row["hit"]
                        or subset == "inpaint_only" and not row["raw_report"])]
        labels = [test_rows[i]["correct"] for i in indices]
        result["matches"][match][subset] = {
            "candidates": len(indices),
            "correct": sum(labels),
            "visual_auc": auc(labels, [scores[i] for i in indices]),
            "raw_report_auc": auc(labels, [float(test_rows[i]["raw_report"]) for i in indices]),
        }
        if subset == "hits":
            inpaint_ranking = sorted((i for i in indices if not test_rows[i]["raw_report"]),
                                     key=lambda i: (-float(scores[i]), test_rows[i]["frame"]))
            result["matches"][match][subset]["inpaint_only_correct_ranks"] = [
                rank + 1 for rank, i in enumerate(inpaint_ranking) if test_rows[i]["correct"]]
            result["matches"][match][subset]["inpaint_only_candidates"] = len(inpaint_ranking)
        if subset == "inpaint_only":
            ranking = sorted(indices, key=lambda i: (-float(scores[i]), test_rows[i]["frame"]))
            result["matches"][match][subset]["correct_candidate_ranks"] = [rank + 1 for rank, i in enumerate(ranking)
                                                                                 if test_rows[i]["correct"]]
        raw_indices = [i for i in indices if test_rows[i]["raw_report"]]
        visual_at_raw_count = sorted(indices, key=lambda i: (-float(scores[i]), test_rows[i]["frame"]))[:len(raw_indices)]
        result["matches"][match][subset]["matched_raw_report_count"] = {
            "reported": len(raw_indices),
            "raw_correct": sum(test_rows[i]["correct"] for i in raw_indices),
            "visual_correct": sum(test_rows[i]["correct"] for i in visual_at_raw_count),
        }
        for fraction in (0.5, 0.75):
            count = round(len(indices) * fraction)
            selected = sorted(indices, key=lambda i: (-float(scores[i]), test_rows[i]["frame"]))[:count]
            result["matches"][match][subset][f"visual_{fraction}"] = {
                "reported": count,
                "correct": sum(test_rows[i]["correct"] for i in selected),
            }
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
