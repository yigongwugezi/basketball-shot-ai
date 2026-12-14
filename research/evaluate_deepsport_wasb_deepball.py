"""Frozen basketball-trained WASB DeepBall family on DeepSport initial arenas."""

import hashlib
import json
import math
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_p_eye_01_wasb import WASB, affine_transform, get_affine_transform, preprocess  # noqa: E402
from models import build_model  # noqa: E402


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/deepsport-v8.zip")
ARCHIVE_SHA = "306ed1df96eb81e92d61c6620dee47ba1e818d2d68d2b1c152fd2754f4462a9c"
OUTPUT = Path(__file__).with_name("DEEPSPORT_WASB_DEEPBALL_FROZEN_SCORE_2026-09-21.json")
HELDOUT = {"KS-FR-CAEN", "KS-FR-LIMOGES", "KS-FR-ROANNE"}
MODELS = {
    "deepball": ("deepball.yaml", "deepball_basketball_best.pth.tar",
                 "7d1d4f4d7f4011bfa085c6e7d28c69d32b2fab32197ecc609efabdc95eb2af47"),
    "deepball_large": ("deepball_large.yaml", "deepball-large_basketball_best.pth.tar",
                       "387878a2f45e6d9e1e3c2867c87f454b7d9676e6e546bd979301b52ec2832dfd"),
}
THRESHOLDS = (.05, .25, .5)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidates(heatmap, image_shape, threshold):
    binary = (heatmap > threshold).astype(np.uint8)
    count, labels = cv2.connectedComponents(binary)
    height, width = image_shape[:2]
    inverse = get_affine_transform(np.array([width / 2, height / 2], dtype=np.float32),
                                   max(height, width), 0,
                                   [heatmap.shape[1], heatmap.shape[0]], inv=1)
    found = []
    for label in range(1, count):
        ys, xs = np.where(labels == label)
        weights = heatmap[ys, xs]
        center = affine_transform(np.array([np.average(xs, weights=weights),
                                            np.average(ys, weights=weights)]), inverse)
        found.append({"center": [float(center[0]), float(center[1])],
                      "confidence": float(weights.max())})
    return sorted(found, key=lambda b: -b["confidence"])


def score(rows, threshold):
    per_arena = {}
    for arena in sorted({r["arena"] for r in rows}):
        subset = [r for r in rows if r["arena"] == arena]
        visible = [r for r in subset if r["visible"]]
        invisible = [r for r in subset if not r["visible"]]
        top = [(r, r["candidates"][str(threshold)][0] if r["candidates"][str(threshold)] else None)
               for r in visible]
        per_arena[arena] = {
            "split": "test" if arena in HELDOUT else "development",
            "visible": len(visible), "invisible": len(invisible),
            "visible_with_candidate": sum(b is not None for _, b in top),
            "top1_within_10px": sum(b is not None and math.dist(r["gt"], b["center"]) <= 10
                                      for r, b in top),
            "top1_within_20px": sum(b is not None and math.dist(r["gt"], b["center"]) <= 20
                                      for r, b in top),
            "any_candidate_within_10px": sum(any(math.dist(r["gt"], b["center"]) <= 10
                                               for b in r["candidates"][str(threshold)]) for r in visible),
            "invisible_withheld": sum(not r["candidates"][str(threshold)] for r in invisible),
            "total_candidate_count": sum(len(r["candidates"][str(threshold)]) for r in subset),
        }
    totals = {}
    for split in ("development", "test"):
        arenas = [v for v in per_arena.values() if v["split"] == split]
        fields = ("visible", "invisible", "visible_with_candidate", "top1_within_10px",
                  "top1_within_20px", "any_candidate_within_10px", "invisible_withheld",
                  "total_candidate_count")
        totals[split] = {field: sum(v[field] for v in arenas) for field in fields}
        totals[split]["arena_macro_10px_recall"] = statistics.mean(
            v["top1_within_10px"] / v["visible"] for v in arenas if v["visible"])
    return {"totals": totals, "per_arena": per_arena}


def main():
    torch.set_num_threads(4)
    if sha256(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("DeepSport archive hash changed")
    result = {"protocol": {
        "source_split": "author's CAEN/LIMOGES/ROANNE held-out arenas; other 12 development",
        "image": "annotated camera full *_0.png; single-frame model input",
        "model_family": "WASB author's basketball DeepBall and DeepBall-Large weights",
        "pretraining_data": "WASB GET_STARTED describes SAM NBA_data source, distinct named matches from DeepSport European arenas; exact frame overlap unaudited",
        "checkpoint_inference": "WASB model config/default affine preprocess; class-1 softmax heatmap; weighted connected-component center",
        "thresholds": THRESHOLDS, "primary_threshold": .5,
        "pixel_tolerances": [10, 20], "top1": "highest peak-confidence component",
        "visibility": "visible true positive, visible false explicit negative",
        "no_tuning": "both models and all thresholds declared before DeepSport test outputs"},
              "archive": str(ARCHIVE), "archive_sha256": ARCHIVE_SHA,
              "wasb_repo": str(WASB), "wasb_repo_commit": "923462cacdeb3353b84ddebdedb3f4b7a8553b0f",
              "models": {}, "runs": {}}
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        for name, (config_name, weight_name, expected_hash) in MODELS.items():
            weight = WASB / "pretrained_weights" / weight_name
            if sha256(weight) != expected_hash:
                raise ValueError(f"weight hash changed: {name}")
            config = OmegaConf.load(WASB / "src" / "configs" / "model" / config_name)
            model = build_model(OmegaConf.create({"model": config}))
            model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=False)["model_state_dict"])
            model.eval()
            result["models"][name] = {"weights": str(weight), "sha256": expected_hash,
                                       "config": config_name, "input_width": int(config.inp_width),
                                       "input_height": int(config.inp_height)}
            predictions = []
            with torch.inference_mode():
                for index, record in enumerate(records, 1):
                    ball = next(a for a in record["annotations"] if a["type"] == "ball")
                    camera = ball["image"] + 1
                    stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
                    calib = json.loads(archive.read(stem + ".json"))["calibration"]
                    gt, _ = cv2.projectPoints(
                        np.asarray(ball["center"], dtype=np.float64).reshape(1, 1, 3),
                        np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
                        np.asarray(calib["T"], dtype=np.float64),
                        np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
                        np.asarray(calib["kc"], dtype=np.float64))
                    frame = cv2.imdecode(np.frombuffer(archive.read(stem + "_0.png"), np.uint8),
                                         cv2.IMREAD_COLOR)
                    if frame is None or frame.shape[:2] != (calib["img_height"], calib["img_width"]):
                        raise ValueError(f"image/calibration mismatch: {stem}")
                    tensor = preprocess(frame, int(config.inp_width), int(config.inp_height)).unsqueeze(0)
                    heatmap = torch.softmax(model(tensor)[0], dim=1)[0, 1].cpu().numpy()
                    predictions.append({"key": stem, "arena": record["arena_label"],
                                        "split": "test" if record["arena_label"] in HELDOUT else "development",
                                        "visible": ball["visible"], "gt": gt.reshape(2).tolist(),
                                        "heatmap_max": float(heatmap.max()),
                                        "candidates": {str(t): candidates(heatmap, frame.shape, t) for t in THRESHOLDS}})
                    if index % 25 == 0:
                        print(name, index, "/", len(records), flush=True)
            result["runs"][name] = {"scores": {str(t): score(predictions, t) for t in THRESHOLDS},
                                    "predictions": predictions}
            OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print("finished", name, result["runs"][name]["scores"]["0.5"]["totals"], flush=True)


if __name__ == "__main__":
    main()
