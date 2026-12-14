"""Score diverse zero-training motion baselines against pseudo and sparse-human futures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import train_test_split

SCALE = np.array([1920.0, 1080.0], dtype=np.float32)


def build_windows(root: Path, sport: str):
    info = json.loads((root / "annotations/dataset_info.json").read_text())
    split_of = {int(uid): split for split, uids in info["splits"].items() for uid in uids}
    xs, ys, uids, starts, human = [], [], [], [], {}
    for clip in info["clips"]:
        if clip["sport"] != sport:
            continue
        uid, match, rnd = int(clip["clip_uid"]), clip["match_id"], clip["round_id"]
        track = pd.read_csv(root / sport / "interp_ball" / match / rnd / "results.csv")
        xy = track[["X", "Y"]].to_numpy(np.float32)
        occupied = ((track.X != 0) | (track.Y != 0) | (track.Visibility != 0)).to_numpy()
        ann = json.loads((root / "annotations/clip_annot" / f"{uid}.json").read_text())
        human[uid] = {int(f): tuple(v["ball"]) for f, v in ann["annotation"].items()}
        for start in range(len(track) - 24):
            if occupied[start:start + 25].all():
                xs.append(xy[start:start + 20] / SCALE)
                ys.append(xy[start + 20:start + 25] / SCALE)
                uids.append(uid); starts.append(start)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(uids), np.asarray(starts), human, split_of


def score(pred, target, eval_idx, uids, starts, human):
    ppx, tpx = pred * SCALE, target[eval_idx] * SCALE
    dist = np.linalg.norm(ppx - tpx, axis=-1)
    anchor_dist, clip_anchor = [], defaultdict(list)
    for row, idx in enumerate(eval_idx):
        uid, start = int(uids[idx]), int(starts[idx])
        for step in range(5):
            label = human[uid].get(start + 20 + step)
            if label and int(label[0]) == 1:
                error = float(np.linalg.norm(ppx[row, step] - np.asarray(label[1:3])))
                anchor_dist.append(error); clip_anchor[uid].append(error)
    return {
        "pseudo_ADE_px": float(dist.mean()),
        "pseudo_FDE_px": float(dist[:, -1].mean()),
        "human_anchor_count": len(anchor_dist),
        "human_anchor_micro_ADE_px": float(np.mean(anchor_dist)),
        "human_anchor_clip_macro_ADE_px": float(np.mean([np.mean(v) for v in clip_anchor.values()])),
        "human_anchor_clips": len(clip_anchor),
    }


def polynomial(x: np.ndarray, history: int, degree: int) -> np.ndarray:
    values = x[:, -history:]
    t = np.arange(history, dtype=float)
    future = np.arange(history, history + 5, dtype=float)
    design = np.vander(t, N=degree + 1, increasing=True)
    future_design = np.vander(future, N=degree + 1, increasing=True)
    projection = future_design @ np.linalg.pinv(design)
    return np.einsum("fh,bhc->bfc", projection, values).astype(np.float32)


def median_velocity(x: np.ndarray, history: int) -> np.ndarray:
    velocity = np.median(np.diff(x[:, -history:], axis=1), axis=1)
    return np.stack([x[:, -1] + velocity * step for step in range(1, 6)], axis=1)


def predictors(x: np.ndarray) -> dict[str, np.ndarray]:
    last = x[:, -1]
    return {
        "last_position": np.repeat(last[:, None], 5, axis=1),
        "last_velocity": np.stack([last + (x[:, -1] - x[:, -2]) * s for s in range(1, 6)], axis=1),
        "median_velocity_h5": median_velocity(x, 5),
        "median_velocity_h10": median_velocity(x, 10),
        "linear_h5": polynomial(x, 5, 1),
        "linear_h10": polynomial(x, 10, 1),
        "linear_h20": polynomial(x, 20, 1),
        "quadratic_h5": polynomial(x, 5, 2),
        "quadratic_h10": polynomial(x, 10, 2),
        "quadratic_h20": polynomial(x, 20, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = {"protocol": "Zero-training deterministic predictors on the same fixed official-test/random-held-out windows as the LSTM audit", "sports": {}}
    for sport in ("badminton", "tabletennis", "tennis"):
        x, y, uids, starts, human, split_of = build_windows(args.root, sport)
        _, random_test = train_test_split(np.arange(len(x)), test_size=.2, random_state=42, shuffle=True)
        official_test = {uid for uid, split in split_of.items() if split == "test"}
        eval_idx = np.asarray([i for i in random_test if int(uids[i]) in official_test])
        methods = {name: score(pred, y, eval_idx, uids, starts, human) for name, pred in predictors(x[eval_idx]).items()}
        names = list(methods)
        pseudo = np.asarray([methods[n]["pseudo_ADE_px"] for n in names])
        human_macro = np.asarray([methods[n]["human_anchor_clip_macro_ADE_px"] for n in names])
        pseudo_order = sorted(names, key=lambda n: methods[n]["pseudo_ADE_px"])
        human_order = sorted(names, key=lambda n: methods[n]["human_anchor_clip_macro_ADE_px"])
        output["sports"][sport] = {
            "fixed_eval_windows": len(eval_idx), "methods": methods,
            "pseudo_ranking_best_to_worst": pseudo_order,
            "human_ranking_best_to_worst": human_order,
            "kendall_tau": float(kendalltau(pseudo, human_macro).statistic),
            "spearman_rho": float(spearmanr(pseudo, human_macro).statistic),
            "pseudo_winner": pseudo_order[0], "human_winner": human_order[0],
            "winner_changed": pseudo_order[0] != human_order[0],
            "pseudo_winner_human_regret_fraction": methods[pseudo_order[0]]["human_anchor_clip_macro_ADE_px"] / methods[human_order[0]]["human_anchor_clip_macro_ADE_px"] - 1,
        }
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
