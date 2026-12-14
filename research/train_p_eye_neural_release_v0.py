#!/usr/bin/env python3
"""Offline neural release-timing pilot on previously reviewed P-EYE signals.

This experiment does not change the product pipeline. Both data collections are
burned development material; its scores are not publication evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch import nn


ROOT = Path(r"local/data/benchmarks/P-EYE-01")
TRAIN_SIGNALS = ROOT / "FRESH_EXAM_V3_SOURCE_01/V5_EVENT_LOCAL_RELEASE/RELEASE_SIGNALS_V1.json"
TRAIN_LABELS = ROOT / "FRESH_EXAM_V3_SOURCE_01/FRESH_V3_RELEASE_GT_V1.json"
TRAIN_MANIFEST = ROOT / "FRESH_EXAM_V3_SOURCE_01/FROZEN_FRESH25.json"
PILOT_SIGNALS = ROOT / "V5_CROSS_SOURCE_REGRESSION/RELEASE_SIGNALS_V1.json"
PILOT_LABELS = ROOT / "V5_CROSS_SOURCE_REGRESSION/CROSS_SOURCE_RELEASE_GT_V1.json"
RULE_RESULTS = ROOT / "V5_CROSS_SOURCE_REGRESSION/P_EYE_V5_CROSS_SOURCE_RELEASE_ABLATION_V1.json"
FEATURES = ("wrist_distance", "distance_change", "ball_speed", "upward_speed", "wrist_confidence", "direct_observation")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def features_for_case(case: dict) -> tuple[list[int], torch.Tensor]:
    """Use only signals available at inference; never read event or release labels."""
    rows = case["signals"]
    if not rows:
        raise ValueError("a case with no ball/pose signals cannot be timed")
    frames, vectors = [], []
    previous = None
    previous_distance = None
    for row in rows:
        frame = int(row["frame"])
        if frames and frame <= frames[-1]:
            raise ValueError("signal frames must be strictly increasing")
        ball = row["ball_xy"]
        diameter = max(float(row["ball_diameter_px"]), 1.0)
        wrists = [w for w in row.get("wrists", []) if w.get("distance_diameters") is not None]
        wrist = min(wrists, key=lambda w: float(w["distance_diameters"])) if wrists else None
        distance = float(wrist["distance_diameters"]) if wrist else 10.0
        consecutive = previous is not None and frame == frames[-1] + 1
        change = distance - previous_distance if consecutive and previous_distance is not None else 0.0
        speed = math.dist(ball, previous) / diameter if consecutive else 0.0
        upward = (previous[1] - ball[1]) / diameter if consecutive else 0.0
        values = (
            min(distance, 10.0) / 5.0,
            max(-5.0, min(change, 5.0)) / 5.0,
            min(speed, 20.0) / 10.0,
            max(-10.0, min(upward, 10.0)) / 10.0,
            float(wrist.get("confidence", 0.0)) if wrist else 0.0,
            float(bool(row.get("direct_ball_observation"))),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite signal at frame {frame}")
        frames.append(frame)
        vectors.append(values)
        previous, previous_distance = ball, distance
    return frames, torch.tensor(vectors, dtype=torch.float32)


class ReleaseNet(nn.Module):
    """Small temporal evidence encoder with one logit per observed frame."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(len(FEATURES), 24, 5, padding=2), nn.ReLU(),
            nn.Conv1d(24, 24, 5, padding=2), nn.ReLU(),
            nn.Conv1d(24, 1, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values.T.unsqueeze(0)).flatten()


def examples(signals_path: Path, labels_path: Path, key: str) -> list[dict]:
    signals = read(signals_path)
    if signals.get("ground_truth_read") is not False:
        raise ValueError(f"signal provenance is not GT-blind: {signals_path}")
    labels = {row[key]: row for row in read(labels_path)["cases"]}
    result = []
    for row in signals["cases"]:
        if row[key] not in labels:
            raise ValueError(f"missing independent label: {row[key]}")
        release = labels[row[key]].get("release_frame")
        if not row.get("signals"):
            result.append({"id": row[key], "status": "NO_SIGNALS", "label": release})
            continue
        frames, values = features_for_case(row)
        if release is None or int(release) not in frames:
            raise ValueError(f"release not represented by available signal frames: {row[key]}")
        result.append({"id": row[key], "status": "AVAILABLE", "frames": frames,
                       "values": values, "target": frames.index(int(release)), "label": int(release)})
    return result


def train(rows: list[dict], epochs: int, seed: int) -> ReleaseNet:
    random.seed(seed)
    torch.manual_seed(seed)
    model = ReleaseNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for _ in range(epochs):
        order = list(rows)
        random.shuffle(order)
        model.train()
        for row in order:
            logits = model(row["values"])
            loss = nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([row["target"]]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def score(model: ReleaseNet, rows: list[dict]) -> dict:
    predictions = []
    with torch.no_grad():
        for row in rows:
            if row["status"] != "AVAILABLE":
                predictions.append({"id": row["id"], "status": "NO_SIGNALS", "release_frame": None})
                continue
            index = int(model(row["values"]).argmax())
            predicted = row["frames"][index]
            predictions.append({"id": row["id"], "status": "PREDICTED", "release_frame": predicted,
                                "label": row["label"], "absolute_error_frames": abs(predicted - row["label"])})
    evaluated = [row for row in predictions if row["status"] == "PREDICTED"]
    return {"cases": len(rows), "timed": len(evaluated),
            "within_2_frames": sum(row["absolute_error_frames"] <= 2 for row in evaluated),
            "mean_absolute_error_frames": sum(row["absolute_error_frames"] for row in evaluated) / len(evaluated) if evaluated else None,
            "predictions": predictions}


def saved_rule_score(rows: list[dict]) -> dict:
    """Compare the already frozen rule result on the same three old clips."""
    rule_rows = {row["benchmark"]: row for row in read(RULE_RESULTS)["cases"]}
    if set(rule_rows) != {row["id"] for row in rows}:
        raise ValueError("saved rule and neural pilot use different clips")
    predictions = []
    for row in rows:
        predicted = rule_rows[row["id"]].get("release_frame")
        predictions.append({"id": row["id"], "release_frame": predicted, "label": row["label"],
                            "absolute_error_frames": None if predicted is None else abs(predicted - row["label"])})
    timed = [row for row in predictions if row["release_frame"] is not None]
    return {"cases": len(rows), "timed": len(timed),
            "within_2_frames": sum(row["absolute_error_frames"] <= 2 for row in timed),
            "mean_absolute_error_frames": sum(row["absolute_error_frames"] for row in timed) / len(timed) if timed else None,
            "predictions": predictions, "source": str(RULE_RESULTS),
            "source_sha256": hashlib.sha256(RULE_RESULTS.read_bytes()).hexdigest()}


def predict_unlabeled(model: ReleaseNet, signals_path: Path) -> list[dict]:
    source = read(signals_path)
    if source.get("ground_truth_read") is not False:
        raise ValueError("prediction input must be a GT-blind signal export")
    predictions = []
    with torch.no_grad():
        for row in source["cases"]:
            identifier = row.get("benchmark", row.get("case"))
            if not row.get("signals"):
                predictions.append({"id": identifier, "release_frame": None, "status": "NO_SIGNALS"})
                continue
            frames, values = features_for_case(row)
            predictions.append({"id": identifier, "release_frame": frames[int(model(values).argmax())],
                                "status": "PREDICTED_UNQUALIFIED"})
    return predictions


def self_test() -> None:
    case = {"signals": [
        {"frame": 3, "ball_xy": [0, 2], "ball_diameter_px": 2,
         "wrists": [{"distance_diameters": 0.5, "confidence": 0.8}], "direct_ball_observation": True},
        {"frame": 4, "ball_xy": [0, 0], "ball_diameter_px": 2,
         "wrists": [{"distance_diameters": 2.0, "confidence": 0.7}], "direct_ball_observation": True},
    ]}
    frames, values = features_for_case(case)
    assert frames == [3, 4] and values.shape == (2, len(FEATURES))
    assert abs(float(values[1, 1]) - 0.3) < 1e-6
    assert ReleaseNet()(values).shape == (2,)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(r"local/reviews/neural_release_pilot_20261112"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--predict-signals", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("self-test passed")
        return
    if args.predict_signals:
        checkpoint_path = args.checkpoint or args.output / "release_net_v0.pt"
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if tuple(saved["features"]) != FEATURES:
            raise ValueError("checkpoint feature schema differs from this script")
        model = ReleaseNet()
        model.load_state_dict(saved["state_dict"])
        model.eval()
        result = {"status": "UNQUALIFIED_RESEARCH_PREDICTIONS", "source": str(args.predict_signals),
                  "checkpoint": str(checkpoint_path),
                  "predictions": predict_unlabeled(model, args.predict_signals)}
        args.output.mkdir(parents=True, exist_ok=True)
        destination = args.output / "predictions_from_checkpoint.json"
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(destination)
        return
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    training = examples(TRAIN_SIGNALS, TRAIN_LABELS, "case")
    pilot = examples(PILOT_SIGNALS, PILOT_LABELS, "benchmark")
    manifest = read(TRAIN_MANIFEST)
    if {row["case"] for row in manifest["cases"]} != {row["id"] for row in training}:
        raise ValueError("training examples do not match frozen source manifest")
    fit_rows = [row for row in training if row["status"] == "AVAILABLE"]
    model = train(fit_rows, args.epochs, args.seed)
    report = {
        "status": "BURNED_DEVELOPMENT_PROTOTYPE_NOT_PAPER_EVIDENCE",
        "model": "six-signal, two-layer temporal convolution with per-frame release logits",
        "features": FEATURES,
        "training": {"source": str(TRAIN_SIGNALS), "source_sha256": hashlib.sha256(TRAIN_SIGNALS.read_bytes()).hexdigest(),
                     "labeled_cases": len(training), "timing_train_cases": len(fit_rows),
                     "independent_parent_source_units": 1, "parent_source_unit": manifest["source_unit"],
                     "parent_video_sha256": manifest["source_sha256"], "epochs": args.epochs, "seed": args.seed},
        "training_fit": score(model, training),
        "cross_source_old_development": score(model, pilot),
        "same_clip_saved_rule": saved_rule_score(pilot),
        "limits": "Existing ball tracks and pose are given. No shooter/ball identity head or calibrated rejection head. All evaluation material was previously inspected; no blind or publication-grade test.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "release_net_v0.pt"
    torch.save({"state_dict": model.state_dict(), "features": FEATURES,
                "training_scope": report["status"]}, checkpoint)
    report["checkpoint"] = {"path": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output),
                      "training_fit": {key: report["training_fit"][key] for key in ("cases", "timed", "within_2_frames", "mean_absolute_error_frames")},
                      "cross_source_old_development": {key: report["cross_source_old_development"][key] for key in ("cases", "timed", "within_2_frames", "mean_absolute_error_frames")},
                      "same_clip_saved_rule": {key: report["same_clip_saved_rule"][key] for key in ("cases", "timed", "within_2_frames", "mean_absolute_error_frames")}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
