"""Strong simple baseline: densify sparse human residuals by linear interpolation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from experiment_racketvision_leakage_ball_lstm import (
    SCALE, build_windows, predict, score, train_model,
)


def corrected_targets(root, sport, pseudo, uids, starts):
    info = json.loads((root / "annotations/dataset_info.json").read_text())
    clips = {int(c["clip_uid"]): c for c in info["clips"] if c["sport"] == sport}
    residual = {}
    for uid, clip in clips.items():
        match, rnd = clip["match_id"], clip["round_id"]
        track = pd.read_csv(root / sport / "interp_ball" / match / rnd / "results.csv")
        ann = json.loads((root / "annotations/clip_annot" / f"{uid}.json").read_text())
        af, ar = [], []
        for f, obj in ann["annotation"].items():
            f = int(f); vis, x, y = obj["ball"]
            if int(vis) != 1 or f >= len(track):
                continue
            row = track.iloc[f]
            if int(row.Visibility) > 0 and (float(row.X) != 0 or float(row.Y) != 0):
                af.append(f); ar.append([float(x) - float(row.X), float(y) - float(row.Y)])
        if len(af) >= 2:
            frames = np.arange(len(track))
            ar = np.asarray(ar)
            residual[uid] = np.stack([np.interp(frames, af, ar[:, j]) for j in range(2)], axis=1)
    out = pseudo.copy()
    for i, (uid, start) in enumerate(zip(uids, starts)):
        if int(uid) in residual:
            out[i] += residual[int(uid)][int(start) + 20:int(start) + 25] / SCALE
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--sport", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    x, pseudo, uids, starts, human, split_of = build_windows(args.root, args.sport)
    corrected = corrected_targets(args.root, args.sport, pseudo, uids, starts)
    all_idx = np.arange(len(x))
    _, random_test = train_test_split(all_idx, test_size=.2, random_state=42, shuffle=True)
    test_uids = {u for u, split in split_of.items() if split == "test"}
    eval_idx = np.asarray([i for i in random_test if int(uids[i]) in test_uids])
    group_train = np.asarray([i for i in all_idx if split_of[int(uids[i])] in {"train", "val"}])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, curve = train_model(x, corrected, group_train, args.epochs, device)
    result = score(predict(model, x, eval_idx, device), pseudo, eval_idx, uids, starts, human)
    out = {
        "sport": args.sport,
        "method": "train on dense targets corrected by per-clip linear interpolation of sparse human-minus-tracker residuals",
        "deployment_input": "uncorrected tracker history",
        "protocol": "clip-disjoint; test human labels used only for scoring",
        "epochs": args.epochs,
        "result": result,
        "loss_curve": curve,
        "caution": "simple baseline may smear residuals across real impacts; no contact labels are claimed",
    }
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
