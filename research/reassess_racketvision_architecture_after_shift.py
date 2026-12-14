"""Rerun fixed public proxy-trained architectures and correct dense-label timestamps."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from experiment_racketvision_architecture_ranking import MLP, Recurrent, TCN, predict, train
from experiment_racketvision_leakage_ball_lstm import SCALE, build_windows


def human_scores(pred, eval_idx, uids, starts, human, match_of):
    errors = {"original": defaultdict(list), "shifted": defaultdict(list)}
    for row, idx in enumerate(eval_idx):
        uid, start = int(uids[idx]), int(starts[idx])
        for step in range(5):
            pseudo_frame = start + 20 + step
            point = pred[row, step] * SCALE
            for rule, human_frame in (("original", pseudo_frame), ("shifted", pseudo_frame - 1)):
                label = human[uid].get(human_frame)
                if label and int(label[0]) == 1:
                    errors[rule][(uid, human_frame)].append(float(np.linalg.norm(point - label[1:3])))
    paired = errors["original"].keys() & errors["shifted"].keys()
    result = {}
    for rule, rows in errors.items():
        by_clip, by_match = defaultdict(list), defaultdict(list)
        for (uid, _), values in rows.items():
            error = float(np.mean(values))
            by_clip[uid].append(error)
            by_match[match_of[uid]].append(error)
        paired_by_match = defaultdict(list)
        for uid, frame in paired:
            paired_by_match[match_of[uid]].append(float(np.mean(rows[(uid, frame)])))
        result[rule] = {"anchor_frames": len(rows), "clips": len(by_clip), "matches": len(by_match),
                        "clip_macro_px": float(np.mean([np.mean(v) for v in by_clip.values()])),
                        "match_macro_px": float(np.mean([np.mean(v) for v in by_match.values()])),
                        "paired_anchor_frames": len(paired), "paired_matches": len(paired_by_match),
                        "paired_match_macro_px": float(np.mean([np.mean(v) for v in paired_by_match.values()]))}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sport", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info = json.loads((args.root / "annotations/dataset_info.json").read_text())
    match_of = {int(clip["clip_uid"]): clip["match_id"] for clip in info["clips"]}
    x, y, uids, starts, human, split_of = build_windows(args.root, args.sport)
    indices = np.arange(len(x))
    group_train = np.asarray([i for i in indices if split_of[int(uids[i])] in {"train", "val"}])
    _, random_test = train_test_split(indices, test_size=.2, random_state=42, shuffle=True)
    eval_idx = np.asarray([i for i in random_test if split_of[int(uids[i])] == "test"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factories = {"mlp": MLP, "gru": lambda: Recurrent("gru"),
                 "lstm": lambda: Recurrent("lstm"), "tcn": TCN}
    output = {"protocol": "racketvision_architecture_shift_reassessment_freeze_2026-09-24.json",
              "sport": args.sport, "seed": 42, "epochs": 8,
              "training_windows": len(group_train), "test_windows": len(eval_idx), "methods": {}}
    for name, factory in factories.items():
        model, _ = train(factory(), x, y, group_train, 8, device)
        prediction = predict(model, x, eval_idx, device)
        output["methods"][name] = {"pseudo_ADE_px": float(np.linalg.norm(
            (prediction - y[eval_idx]) * SCALE, axis=-1).mean()),
            "human": human_scores(prediction, eval_idx, uids, starts, human, match_of)}
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(args.sport, name, output["methods"][name]["human"], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output["winners"] = {
        "pseudo": min(output["methods"], key=lambda n: output["methods"][n]["pseudo_ADE_px"]),
        **{rule: min(output["methods"], key=lambda n: output["methods"][n]["human"][rule]["match_macro_px"])
           for rule in ("original", "shifted")},
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("winners", output["winners"], flush=True)


if __name__ == "__main__":
    main()
