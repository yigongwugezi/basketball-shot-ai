"""Count forecast windows exposed to large jumps in author's first-racket feature."""

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


class BallTrajectoryDataset:
    def __init__(self, samples=None, **_):
        self.samples = samples or []


def main():
    parser = argparse.ArgumentParser()
    for arg in ("root", "pkl", "sport", "output"):
        parser.add_argument(f"--{arg}", required=True)
    args = parser.parse_args()
    info = json.loads((Path(args.root) / "annotations/dataset_info.json").read_text())
    split_by_uid = {int(uid): split for split, ids in info["splits"].items() for uid in ids}
    uid_by_name = {(c["sport"], c["match_id"], c["round_id"]): int(c["clip_uid"])
                   for c in info["clips"]}
    with Path(args.pkl).open("rb") as stream:
        data = pickle.load(stream)
    samples = data["train_samples"] + data["test_samples"]
    grouped = {split: defaultdict(list) for split in ("train", "val", "test")}
    scale = np.array([1920., 1080.], np.float32)
    for sample in samples:
        racket = np.asarray(sample["history_rkt"], np.float32)
        ball = np.asarray(sample["history"], np.float32)
        keypoints = racket.reshape(len(racket), 5, 2)
        kp_visible = np.any(keypoints != 0, axis=2)
        visible_count = kp_visible.sum(axis=1)
        valid = visible_count >= 3
        center = (keypoints * kp_visible[:, :, None]).sum(axis=1) / np.maximum(visible_count[:, None], 1)
        center *= scale
        racket_step = np.linalg.norm(np.diff(center, axis=0), axis=-1)
        ball_step = np.linalg.norm(np.diff(ball*scale, axis=0), axis=-1)
        both = valid[:-1] & valid[1:]
        uid = uid_by_name[(str(sample["sport"]), str(sample["match"]), str(sample["sequence"]))]
        split = split_by_uid[uid]
        grouped[split][str(sample["match"])].append({
            "any_valid_pair": bool(both.any()),
            "valid_pair_count": int(both.sum()),
            "jump_300_pair_rate": float(np.mean(racket_step[both] > 300)) if both.any() else 0.0,
            "jump_600_pair_rate": float(np.mean(racket_step[both] > 600)) if both.any() else 0.0,
            **{f"jump_{limit}": bool(np.any(both & (racket_step > limit)))
               for limit in (100, 300, 600)},
            "jump_300_ball_under_100": bool(np.any(both & (racket_step > 300) & (ball_step < 100)))
        })
    result = {"protocol": "racketvision_first_racket_jump_visible_correction_freeze_2026-09-24.json",
              "sport": args.sport, "history_len": len(samples[0]["history"]), "splits": {}}
    for split, matches in grouped.items():
        all_windows = [w for windows in matches.values() for w in windows]
        metrics = ["any_valid_pair", "jump_100", "jump_300", "jump_600", "jump_300_ball_under_100"]
        result["splits"][split] = {
            "matches": len(matches), "windows": len(all_windows),
            "mean_valid_pairs_per_window": float(np.mean([w["valid_pair_count"] for w in all_windows])),
            "match_macro_jump_300_pair_rate": float(np.mean([
                np.mean([w["jump_300_pair_rate"] for w in windows]) for windows in matches.values()])),
            "match_macro_jump_600_pair_rate": float(np.mean([
                np.mean([w["jump_600_pair_rate"] for w in windows]) for windows in matches.values()])),
            "window_fraction": {metric: float(np.mean([w[metric] for w in all_windows])) for metric in metrics},
            "match_macro_window_fraction": {metric: float(np.mean([
                np.mean([w[metric] for w in windows]) for windows in matches.values()]))
                for metric in metrics},
            "matches_with_jump_300": sum(any(w["jump_300"] for w in windows) for windows in matches.values())
        }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
