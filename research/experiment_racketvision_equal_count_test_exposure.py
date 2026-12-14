"""Equal-count test-match window exposure on corrected RacketVision trajectories."""

import argparse
import json
from collections import defaultdict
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
    _, random_test = train_test_split(all_ids, test_size=.2, random_state=42, shuffle=True)
    eval_ids = np.asarray([i for i in random_test if split_of[int(uids[i])] == "test"])
    eval_set = set(eval_ids)
    group_train = np.asarray([i for i in all_ids if split_of[int(uids[i])] in {"train", "val"}])
    inserted = np.asarray([i for i in all_ids if split_of[int(uids[i])] == "test" and i not in eval_set])
    remove = set(np.random.default_rng(42).choice(group_train, size=len(inserted), replace=False))
    exposed_train = np.concatenate((np.asarray([i for i in group_train if i not in remove]), inserted))
    assert len(exposed_train) == len(group_train)
    eval_starts = defaultdict(list)
    for i in eval_ids:
        eval_starts[int(uids[i])].append(int(starts[i]))
    overlap = sum(any(abs(int(starts[i])-s)<25 for s in eval_starts[int(uids[i])]) for i in inserted)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loss = train_model(x, pseudo, exposed_train, 20, device)
    pred = predict(model, x, eval_ids, device)
    out = {"protocol": "racketvision_equal_count_test_exposure_freeze_2026-09-24.json", "sport": a.sport,
           "group_training_windows": len(group_train), "exposed_training_windows": len(exposed_train),
           "inserted_test_match_windows": len(inserted), "inserted_windows_overlapping_eval_by_physical_frame": int(overlap),
           "fixed_eval_windows": len(eval_ids),
           "exposed_model": {"proxy_ADE_px": float(np.linalg.norm((pred-pseudo[eval_ids])*SCALE, axis=-1).mean()),
                             "human": human_scores(pred, eval_ids, uids, starts, human, match_of)["original"],
                             "last_train_loss": loss[-1]}}
    a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(a.sport, out["exposed_model"], flush=True)


if __name__ == "__main__":
    main()
