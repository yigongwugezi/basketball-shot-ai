"""Small multi-source full-frame observation heatmap gate."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import MODELS
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from audit_tristate_spatial_evidence_robustness import SEEDS
from evaluate_residual_counterfactual_blend import aurc
from evaluate_selective_corruption_balltrack_pilot import OFFICIAL, WEIGHTS
from experiment_tristate_spatial_evidence import CACHE, predict, train_unfactorized_wide
from train_evidence_split_stems import heatmaps, wbce
from train_single_frame_observation_head import initialize_observation


TRAIN_ROOT = Path(r"local/data/public_data/downloads/Shuttlecock-Trajectory-Dataset")
TEST_ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUTPUT = Path(__file__).with_name("multisource_spatial_observation_2026-09-28.json")
MATCHES = [
    ("am_singles", "match_china2", "singles0"),
    ("am_singles", "match_yewtee", "singles0"),
    ("am_doubles", "match_china", "doubles0"),
    ("am_doubles", "match_clementi", "doubles0"),
]


def patches(video, centers):
    cap = cv2.VideoCapture(str(video))
    ok, current = cap.read()
    if not ok:
        raise RuntimeError(video)
    previous, frame = current, 0
    while True:
        ok, following = cap.read()
        if not ok:
            following = current
        for x, y, payload in centers.get(frame, []):
            patch = np.concatenate([cv2.getRectSubPix(image, (25, 25), (x, y))
                                    for image in (previous, current, following)], axis=2)
            yield patch.transpose(2, 0, 1), payload
        if not ok:
            break
        previous, current = current, following
        frame += 1
    cap.release()


def choose(values, count):
    if len(values) <= count:
        return values
    return [values[index] for index in np.linspace(0, len(values) - 1, count).round().astype(int)]


def training_frames(cfg):
    images, coords, visible, sources = [], [], [], []
    for split in ("Amateur", "Professional"):
        for folder in sorted((TRAIN_ROOT / split).glob("match*")):
            video = sorted((folder / "video").glob("*.mp4"))[0]
            rows = list(csv.DictReader((folder / "csv" / f"{video.stem}_ball.csv").open(
                encoding="utf-8-sig")))
            selected = set(choose([i for i, row in enumerate(rows) if row["Visibility"] == "1"], 24)
                           + choose([i for i, row in enumerate(rows) if row["Visibility"] == "0"], 12))
            cap = cv2.VideoCapture(str(video))
            frame = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if frame in selected:
                    height, width = image.shape[:2]
                    row = rows[frame]
                    images.append(cv2.resize(image, (cfg.width, cfg.height)).transpose(2, 0, 1))
                    coords.append((float(row["X"]) * cfg.width / width,
                                   float(row["Y"]) * cfg.height / height))
                    visible.append(row["Visibility"] == "1")
                    sources.append(f"{split}/{folder.name}")
                frame += 1
            cap.release()
    return (torch.from_numpy(np.asarray(images)).float().div_(255),
            torch.tensor(coords, dtype=torch.float32),
            torch.tensor(visible), sources)


def train_observation(cfg, device):
    temporal = MODELS.build(cfg.model).to(device).eval()
    temporal.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True)["state_dict"])
    import model
    observation = model.TrackNet(in_dim=3, out_dim=1, mixup=False, last_only=True).to(device)
    initialize_observation(temporal, observation)
    del temporal
    images, coords, visible, sources = training_frames(cfg)
    counts = torch.bincount(visible.long(), minlength=2)
    weights = 1 / counts[visible.long()]
    sampler = WeightedRandomSampler(weights, len(visible), generator=torch.Generator().manual_seed(42))
    loader = DataLoader(TensorDataset(images, coords, visible), batch_size=2, sampler=sampler)
    optimizer = torch.optim.Adam(observation.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    losses = []
    observation.train()
    for epoch in range(3):
        total = 0.0
        for frames, xy, reportable in loader:
            frames, xy = frames.to(device), xy.to(device)
            reportable = reportable.to(device).float()
            target = heatmaps(xy, cfg.height, cfg.width) * reportable[:, None, None, None]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                prediction = observation.forward(frames=frames)[0]
            prediction = prediction.float()
            peak = prediction.flatten(1).amax(1).clamp(1e-7, 1 - 1e-7)
            visibility_loss = -(reportable * peak.log() + (1 - reportable) * (1 - peak).log()).mean()
            loss = wbce(prediction, target) + .25 * visibility_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite observation loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(observation.parameters(), 1)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
        losses.append(total / len(loader))
        print(json.dumps({"epoch": epoch + 1, "loss": losses[-1]}), flush=True)
    return observation.eval(), {"samples": len(images), "sources": len(set(sources)),
                                "visibility_counts": counts.tolist(), "losses": losses}


def test_candidates():
    records, patch_images = [], []
    for domain, match, stem in MATCHES:
        with zipfile.ZipFile(TEST_ROOT / f"{domain}.zip") as archive:
            prefix = f"{domain}/{match}"
            truth = {int(row["Frame"]): row for row in csv.DictReader(io.StringIO(
                archive.read(f"{prefix}/ball_trajectory/{stem}_ball.csv").decode("utf-8-sig")))}
            hits = {int(row["frame"]) for row in csv.DictReader(io.StringIO(
                archive.read(f"{prefix}/player_hit/{stem}.mp4_player_hit.csv").decode("utf-8-sig")))
                if int(row["player_hit"]) > 0}
        rows = list(csv.DictReader((TEST_ROOT / "tracknetv3_eval" / match /
                                    f"{stem}_ball.csv").open()))
        candidates = {}
        for frame, row in enumerate(rows):
            if frame not in truth or int(row["Visibility"]) != 1:
                continue
            x, y = float(row["X"]), float(row["Y"])
            gt = truth[frame]
            correct = int(gt["Visibility"]) == 1 and np.hypot(
                x - float(gt["X"]), y - float(gt["Y"])) <= 10
            payload = {"match": match, "frame": frame, "x": x, "y": y,
                       "correct": bool(correct), "visible": int(gt["Visibility"]) == 1,
                       "hit": frame in hits}
            candidates[frame] = [(x, y, payload)]
        video = TEST_ROOT / "tracknetv3_eval" / match / f"{stem}.mp4"
        for image, payload in patches(video, candidates):
            patch_images.append(image)
            records.append(payload)
    return records, torch.from_numpy(np.asarray(patch_images)).float().div_(255)


def observation_scores(network, records, cfg, device):
    grouped = {}
    for index, row in enumerate(records):
        grouped.setdefault(row["match"], {})[row["frame"]] = index
    scores = np.zeros(len(records), dtype=np.float32)
    for _, match, stem in MATCHES:
        if match not in grouped:
            continue
        cap = cv2.VideoCapture(str(TEST_ROOT / "tracknetv3_eval" / match / f"{stem}.mp4"))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame, batch, indices = 0, [], []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if frame in grouped[match]:
                batch.append(cv2.resize(image, (cfg.width, cfg.height)).transpose(2, 0, 1))
                indices.append(grouped[match][frame])
            if len(batch) == 16:
                score_batch(network, batch, indices, records, scores, width, height, device)
                batch, indices = [], []
            frame += 1
        if batch:
            score_batch(network, batch, indices, records, scores, width, height, device)
        cap.release()
    return scores


def score_batch(network, batch, indices, records, scores, width, height, device):
    frames = torch.from_numpy(np.asarray(batch)).float().div_(255).to(device)
    with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
        maps = network.forward(frames=frames)[0][:, 0].float().cpu().numpy()
    for heatmap, index in zip(maps, indices):
        x = round(records[index]["x"] * heatmap.shape[1] / width)
        y = round(records[index]["y"] * heatmap.shape[0] / height)
        x, y = np.clip(x, 0, heatmap.shape[1] - 1), np.clip(y, 0, heatmap.shape[0] - 1)
        scores[index] = heatmap[max(0, y - 3):y + 4, max(0, x - 3):x + 4].max()


def evaluate(records, baseline, observation, subset):
    result, deltas = {}, []
    for match in sorted({row["match"] for row in records}):
        ids = np.asarray([i for i, row in enumerate(records)
                          if row["match"] == match and (subset == "all" or row["hit"])])
        truth = np.asarray([records[i]["correct"] for i in ids], dtype=int)
        base, obs = aurc(truth, baseline[ids]), aurc(truth, observation[ids])
        result[match] = {"samples": len(ids), "safe": int(truth.sum()),
                         "patch_baseline_aurc": base, "observation_aurc": obs,
                         "delta": obs - base}
        deltas.append(obs - base)
    result["macro"] = {"delta": float(np.mean(deltas)),
                       "matches_improved": f"{sum(value < 0 for value in deltas)}/4"}
    return result


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    sys.path.insert(0, str(OFFICIAL))
    import model  # noqa: F401
    cfg = Config.fromfile(str(OFFICIAL / "configs/tracknetv3_base.py"), lazy_import=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    observation, training = train_observation(cfg, device)
    records, test_patches = test_candidates()
    observation_values = observation_scores(observation, records, cfg, device)
    cache = np.load(CACHE)
    train_images = torch.from_numpy(cache["train_images"].copy()).float().div_(255)
    train_labels = torch.from_numpy(cache["train_labels"].astype(np.float32))
    baseline_runs = [predict(train_unfactorized_wide(train_images, train_labels, device, seed),
                             test_patches, device) for seed in SEEDS]
    baseline = np.mean(baseline_runs, 0)
    result = {"protocol": "MULTISOURCE_SPATIAL_OBSERVATION_FREEZE_2026-09-28.json",
              "device": device, "training": training, "test_candidates": len(records),
              "all": evaluate(records, baseline, observation_values, "all"),
              "hits": evaluate(records, baseline, observation_values, "hits")}
    primary = result["all"]["macro"]
    result["decision"] = ("GO" if primary["delta"] < 0
                           and primary["matches_improved"] in ("3/4", "4/4") else "NO_GO")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
