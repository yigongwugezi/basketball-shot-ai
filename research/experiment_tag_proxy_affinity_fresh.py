"""Train on frozen TAG V1+V2 development videos and score sealed V3 videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiment_tag_proxy_source_affinity import (
    SCALE,
    SOURCES,
    load_video,
    predict,
    train_model,
    windows,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def per_video_ade(pred: np.ndarray, target: np.ndarray, uids: np.ndarray) -> dict[str, float]:
    error = np.linalg.norm((pred - target) * SCALE, axis=-1).mean(axis=1)
    groups: dict[str, list[float]] = defaultdict(list)
    for uid, value in zip(uids, error):
        groups[str(uid)].append(float(value))
    return {uid: float(np.mean(values)) for uid, values in sorted(groups.items())}


def load_split(data_root: Path, probe_root: Path, selection_path: Path, splits: tuple[str, ...]):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    ids = [row["video_id"] for split in splits for row in selection["selected"].get(split, [])]
    return {uid: load_video(data_root, probe_root, uid) for uid in ids}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-set",
        action="append",
        nargs=3,
        metavar=("DATA_ROOT", "PROBE_ROOT", "SELECTION"),
        required=True,
    )
    parser.add_argument("--test-data-root", type=Path, required=True)
    parser.add_argument("--test-probe-root", type=Path, required=True)
    parser.add_argument("--test-selection", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_videos = {}
    train_files = []
    for data, probe, selection in args.train_set:
        data_root, probe_root, selection_path = Path(data), Path(probe), Path(selection)
        incoming = load_split(data_root, probe_root, selection_path, ("train", "calibration"))
        overlap = train_videos.keys() & incoming.keys()
        if overlap:
            raise RuntimeError(f"duplicate training video ids: {sorted(overlap)}")
        train_videos.update(incoming)
        train_files.append({"selection": str(selection_path), "sha256": sha256(selection_path)})

    test_videos = load_split(
        args.test_data_root,
        args.test_probe_root,
        args.test_selection,
        ("test",),
    )
    overlap = train_videos.keys() & test_videos.keys()
    if overlap:
        raise RuntimeError(f"train/test video overlap: {sorted(overlap)}")

    result = {
        "protocol": (
            "Train one identical two-layer LSTM per SAM2++ output source on V1+V2 train+calibration "
            "videos only; use identical common-proxy training windows; score every model on identical "
            "sealed V3 windows having all three proxies and official human trajectory-0 for all 25 frames."
        ),
        "train_selections": train_files,
        "test_selection": {"path": str(args.test_selection), "sha256": sha256(args.test_selection)},
        "epochs": args.epochs,
        "seed": args.seed,
        "train_video_count": len(train_videos),
        "test_video_count": len(test_videos),
        "models": {},
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for source in SOURCES:
        train_x, train_y, _ = windows(train_videos, source, True, False)
        model = train_model(train_x, train_y[source], args.epochs, device, args.seed)
        eval_x, eval_targets, eval_uids = windows(test_videos, source, True, True)
        pred = predict(model, eval_x, device)
        by_reference = {}
        for reference in (*SOURCES, "human"):
            video_scores = per_video_ade(pred, eval_targets[reference], eval_uids)
            by_reference[reference] = {
                "video_macro_ADE_px": float(np.mean(list(video_scores.values()))),
                "per_video_ADE_px": video_scores,
            }
        result["models"][source] = {
            "train_windows": len(train_x),
            "test_common_windows": len(eval_x),
            "by_reference": by_reference,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(source, {k: v["video_macro_ADE_px"] for k, v in by_reference.items()}, flush=True)
        del model
        torch.cuda.empty_cache()

    rankings = {}
    for reference in (*SOURCES, "human"):
        rankings[reference] = sorted(
            SOURCES,
            key=lambda source: result["models"][source]["by_reference"][reference]["video_macro_ADE_px"],
        )
    human_best = result["models"][rankings["human"][0]]["by_reference"]["human"]["video_macro_ADE_px"]
    result["rankings_best_to_worst"] = rankings
    result["proxy_source_winner_is_same_source"] = {
        source: rankings[source][0] == source for source in SOURCES
    }
    result["human_regret_percent_when_selected_by_proxy"] = {
        reference: 100
        * (
            result["models"][rankings[reference][0]]["by_reference"]["human"]["video_macro_ADE_px"]
            / human_best
            - 1
        )
        for reference in SOURCES
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
