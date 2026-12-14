"""Frozen paired-mask training probe using public TrackNetV2 and kwyoke caches."""

import csv
import io
import json
import math
import os
import zipfile
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from torch import nn


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
OUTPUT = HERE / "paired_visual_evidence_public_pilot_2026-09-24.json"


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(9, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                    nn.Flatten(), nn.Linear(32 * 6 * 6, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, images):
        return self.layers(images).squeeze(1)


def masked_pair(images):
    current = images[:, 3:6]
    border = torch.cat((current[:, :, 0, :], current[:, :, -1, :],
                        current[:, :, 1:-1, 0], current[:, :, 1:-1, -1]), dim=2)
    fill = border.cpu().median(dim=2).values.to(images.device)[:, :, None, None]
    center, placebo = images.clone(), images.clone()
    center[:, 3:6, 9:16, 9:16] = fill
    placebo[:, 3:6, 9:16, 17:24] = fill
    return center, placebo


def train(images, labels, paired):
    torch.manual_seed(42)
    net = Verifier().cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(5):
        net.train()
        for ids in torch.randperm(len(labels)).split(64):
            x, y = images[ids].cuda(), labels[ids].cuda()
            logits = net(x)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            if paired and (y == 1).any():
                center, placebo = masked_pair(x[y == 1])
                loss = loss + 0.5 * nn.functional.softplus(0.2 - (net(placebo) - net(center))).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


def scores(net, images):
    with torch.inference_mode():
        return np.concatenate([net(batch.cuda()).cpu().numpy()
                               for batch in images.split(128)]).tolist()


def attach_visibility(rows):
    aligned = []
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
            hit_files = sorted(n for n in archive.namelist() if "/player_hit/" in n and n.endswith(".csv"))
            for path in hit_files:
                prefix, filename = path.split("/player_hit/")
                hits = list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))
                if not any(int(row["player_hit"]) > 0 for row in hits):
                    continue
                match = prefix.split("/")[1]
                stem = filename.removesuffix(".mp4_player_hit.csv")
                truth_path = f"{prefix}/ball_trajectory/{stem}_ball.csv"
                truth = {int(row["Frame"]): row for row in
                         csv.DictReader(io.StringIO(archive.read(truth_path).decode("utf-8-sig")))}
                full_path = ROOT / "tracknetv3_eval" / match / f"{stem}_ball.csv"
                full = list(csv.DictReader(full_path.open(encoding="utf-8-sig", newline="")))
                aligned.extend((match, frame, int(truth[frame]["Visibility"]))
                               for frame, row in enumerate(full)
                               if frame in truth and int(row["Visibility"]) == 1)
    assert len(aligned) == len(rows), (len(aligned), len(rows))
    for row, (match, frame, visibility) in zip(rows, aligned):
        assert (row["match"], row["frame"]) == (match, frame)
        row["visibility"] = visibility


def evaluate(rows, ordinary, paired):
    result = {}
    for match in sorted({row["match"] for row in rows}):
        ids = [i for i, row in enumerate(rows) if row["match"] == match and row["hit"]]
        raw_k = sum(rows[i]["raw_report"] for i in ids)
        result[match] = {"candidates": len(ids), "raw_flag_count_on_full_pool": raw_k,
                         "raw_flag_correct_on_full_pool": sum(rows[i]["correct"] for i in ids if rows[i]["raw_report"]),
                         "raw_flag_absent_on_full_pool": sum(rows[i]["visibility"] == 0 for i in ids
                                                             if rows[i]["raw_report"]),
                         "selection": {}}
        for label, k in (("raw_count", raw_k), ("50pct", math.floor(len(ids) * 0.5 + 0.5)),
                         ("75pct", math.floor(len(ids) * 0.75 + 0.5))):
            result[match]["selection"][label] = {"k": k}
            for name, values in (("ordinary", ordinary), ("paired", paired)):
                selected = sorted(ids, key=lambda i: (-values[i], rows[i]["frame"]))[:k]
                result[match]["selection"][label][name] = {
                    "correct": sum(rows[i]["correct"] for i in selected),
                    "absent": sum(rows[i]["visibility"] == 0 for i in selected),
                }
    return result


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    data = np.load(ROOT / "tracknetv2_cross_source_patch_cache_all.npz")
    images = torch.from_numpy(data["train_images"].copy()).float().div_(255)
    labels = torch.from_numpy(data["train_labels"].astype(np.float32))
    test = torch.from_numpy(data["test_images"].copy()).float().div_(255)
    rows = [json.loads(row) for row in data["test_rows"]]
    attach_visibility(rows)
    ordinary = scores(train(images, labels, False), test)
    paired = scores(train(images, labels, True), test)
    result = {"train_samples": len(labels), "train_sources": len(set(data["train_sources"])),
              "test_candidates": len(rows), "matches": evaluate(rows, ordinary, paired)}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
