"""Repeat four public supervision targets after aligning proxy rows to visual frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from experiment_racketvision_leakage_ball_lstm import SCALE, predict, train_model
from experiment_racketvision_sparse_anchor_lstm import make_anchor_targets, train as train_sparse
from reassess_racketvision_architecture_after_shift import human_scores


def data_for_sport(root, sport):
    info = json.loads((root / "annotations/dataset_info.json").read_text())
    split_of = {int(uid): split for split, uids in info["splits"].items() for uid in uids}
    match_of = {int(c["clip_uid"]): c["match_id"] for c in info["clips"]}
    xs, ys, corrections, uids, starts, human = [], [], [], [], [], {}
    for clip in info["clips"]:
        if clip["sport"] != sport:
            continue
        uid = int(clip["clip_uid"])
        track = pd.read_csv(root / sport / "interp_ball" / clip["match_id"] / clip["round_id"] / "results.csv")
        ann = json.loads((root / "annotations/clip_annot" / f"{uid}.json").read_text())
        human[uid] = {int(frame): tuple(value["ball"]) for frame, value in ann["annotation"].items()}
        xy = track[["X", "Y"]].to_numpy(np.float32)[1:]
        occupied = ((track.X != 0) | (track.Y != 0) | (track.Visibility != 0)).to_numpy()[1:]
        anchor_frames, anchor_residuals = [], []
        for frame, (visible, x, y) in human[uid].items():
            if int(visible) and frame < len(xy) and occupied[frame]:
                anchor_frames.append(frame)
                anchor_residuals.append([x - xy[frame, 0], y - xy[frame, 1]])
        residual = np.zeros_like(xy)
        if len(anchor_frames) >= 2:
            order = np.argsort(anchor_frames)
            frames = np.asarray(anchor_frames)[order]
            values = np.asarray(anchor_residuals)[order]
            residual = np.stack([np.interp(np.arange(len(xy)), frames, values[:, j])
                                 for j in range(2)], axis=1).astype(np.float32)
        for start in range(len(xy) - 24):
            if occupied[start:start + 25].all():
                xs.append(xy[start:start + 20] / SCALE)
                ys.append(xy[start + 20:start + 25] / SCALE)
                corrections.append(residual[start + 20:start + 25] / SCALE)
                uids.append(uid)
                starts.append(start)
    return (np.asarray(xs, np.float32), np.asarray(ys, np.float32),
            np.asarray(corrections, np.float32), np.asarray(uids), np.asarray(starts),
            human, split_of, match_of)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sport", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    x, pseudo, correction, uids, starts, human, split_of, match_of = data_for_sport(args.root, args.sport)
    anchor, mask = make_anchor_targets(uids, starts, human)
    indices = np.arange(len(x))
    train_idx = np.asarray([i for i in indices if split_of[int(uids[i])] in {"train", "val"}])
    _, random_test = train_test_split(indices, test_size=.2, random_state=42, shuffle=True)
    eval_idx = np.asarray([i for i in random_test if split_of[int(uids[i])] == "test"])
    assert not set(uids[train_idx]) & set(uids[eval_idx])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = {"protocol": "racketvision_physically_aligned_four_targets_freeze_2026-09-24.json",
              "sport": args.sport, "train_windows": len(train_idx), "eval_windows": len(eval_idx),
              "train_human_anchors": int(mask[train_idx].sum()), "methods": {}}
    for mode in ("pseudo_only", "human_only", "pseudo_plus_human", "residual_interpolation"):
        if mode == "pseudo_only":
            model, _ = train_model(x, pseudo, train_idx, 20, device)
        elif mode == "residual_interpolation":
            model, _ = train_model(x, pseudo + correction, train_idx, 20, device)
        else:
            model, _ = train_sparse(x, pseudo, anchor, mask, train_idx, 20,
                                    "human_only" if mode == "human_only" else "pseudo_plus_human", device)
        prediction = predict(model, x, eval_idx, device)
        human_result = human_scores(prediction, eval_idx, uids, starts, human, match_of)["original"]
        output["methods"][mode] = {"pseudo_ADE_px": float(np.linalg.norm(
            (prediction - pseudo[eval_idx]) * SCALE, axis=-1).mean()), "human": human_result}
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(args.sport, mode, output["methods"][mode], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output["winners"] = {
        "proxy": min(output["methods"], key=lambda n: output["methods"][n]["pseudo_ADE_px"]),
        "human": min(output["methods"], key=lambda n: output["methods"][n]["human"]["match_macro_px"]),
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("winners", output["winners"], flush=True)


if __name__ == "__main__":
    main()
