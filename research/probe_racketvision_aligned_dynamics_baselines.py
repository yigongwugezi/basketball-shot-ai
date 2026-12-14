"""No-training motion baselines on the fixed corrected RacketVision evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from experiment_racketvision_leakage_ball_lstm import SCALE
from experiment_racketvision_physically_aligned_four_targets import data_for_sport
from reassess_racketvision_architecture_after_shift import human_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = {"protocol": "racketvision_aligned_dynamics_baselines_freeze_2026-09-24.json", "sports": {}}
    for sport in ("badminton", "tabletennis", "tennis"):
        x, pseudo, _, uids, starts, human, split_of, match_of = data_for_sport(a.root, sport)
        _, random_test = train_test_split(np.arange(len(x)), test_size=.2, random_state=42, shuffle=True)
        ids = np.asarray([i for i in random_test if split_of[int(uids[i])] == "test"])
        history = x[ids]
        last = history[:, -1:, :]
        steps = np.arange(1, 6, dtype=np.float32)[None, :, None]
        candidates = {
            "last_position": np.repeat(last, 5, axis=1),
            "constant_velocity_1": last + steps * (history[:, -1:, :] - history[:, -2:-1, :]),
            "constant_velocity_5": last + steps * (history[:, -1:, :] - history[:, -6:-5, :]) / 5,
        }
        scores = {}
        for name, pred in candidates.items():
            scores[name] = {"proxy_ADE_px": float(np.linalg.norm((pred-pseudo[ids])*SCALE, axis=-1).mean()),
                            "human": human_scores(pred, ids, uids, starts, human, match_of)["original"]}
        out["sports"][sport] = {"eval_windows": len(ids), "methods": scores}
        a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
