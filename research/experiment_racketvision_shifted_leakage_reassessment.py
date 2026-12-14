"""Same architecture/same corrected test windows, random versus match-disjoint training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from experiment_racketvision_leakage_ball_lstm import SCALE, predict, train_model
from experiment_racketvision_physically_aligned_four_targets import data_for_sport
from reassess_racketvision_architecture_after_shift import human_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--sport", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    x, pseudo, _, uids, starts, human, split_of, match_of = data_for_sport(a.root, a.sport)
    all_ids = np.arange(len(x))
    random_train, random_test = train_test_split(all_ids, test_size=.2, random_state=42, shuffle=True)
    group_train = np.asarray([i for i in all_ids if split_of[int(uids[i])] in {"train", "val"}])
    eval_ids = np.asarray([i for i in random_test if split_of[int(uids[i])] == "test"])
    assert not set(match_of[int(uids[i])] for i in group_train) & set(match_of[int(uids[i])] for i in eval_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"protocol": "racketvision_shifted_leakage_reassessment_freeze_2026-09-24.json", "sport": a.sport,
           "windows": {"random_train": len(random_train), "match_disjoint_train": len(group_train), "fixed_eval": len(eval_ids)},
           "models": {}}
    for name, ids in (("random_overlapping", random_train), ("match_disjoint", group_train)):
        model, loss = train_model(x, pseudo, ids, 20, device)
        pred = predict(model, x, eval_ids, device)
        out["models"][name] = {"proxy_ADE_px": float(np.linalg.norm((pred-pseudo[eval_ids])*SCALE, axis=-1).mean()),
                                "human": human_scores(pred, eval_ids, uids, starts, human, match_of)["original"],
                                "last_train_loss": loss[-1]}
        a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(a.sport, name, out["models"][name], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
