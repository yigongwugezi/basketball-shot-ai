"""Minimal public-data HMM control for sparse-anchor keep/correct decisions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


ROOT = Path(r"local/data/public_data/downloads/racketvision_traj_audit/raw_protocol")
OUT = Path(__file__).with_name("racketvision_stateful_anchor_router_pilot_2026-09-23.json")


def rows(proxy_shift=0):
    info = json.loads((ROOT / "annotations/dataset_info.json").read_text(encoding="utf-8"))
    split_of = {int(uid): split for split, uids in info["splits"].items() for uid in uids}
    output = []
    for clip in info["clips"]:
        uid, sport = int(clip["clip_uid"]), clip["sport"]
        annotation = json.loads((ROOT / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        track = pd.read_csv(ROOT / sport / "interp_ball" / clip["match_id"] / clip["round_id"] / "results.csv")
        labels = sorted((int(frame), *item["ball"]) for frame, item in annotation.items())
        for fold in (0, 1):
            anchors = [(frame, np.array([x - float(track.iloc[frame + proxy_shift].X),
                                         y - float(track.iloc[frame + proxy_shift].Y)]))
                       for frame, visible, x, y in labels[fold::2]
                       if int(visible) and frame + proxy_shift < len(track)
                       and int(track.iloc[frame + proxy_shift].Visibility)]
            if len(anchors) < 2:
                continue
            anchor_frames = np.array([item[0] for item in anchors])
            anchor_residuals = np.stack([item[1] for item in anchors])
            for frame, visible, x, y in labels[1 - fold::2]:
                if not int(visible) or frame + proxy_shift >= len(track) or not int(track.iloc[frame + proxy_shift].Visibility):
                    continue
                k = int(np.searchsorted(anchor_frames, frame))
                left = max(0, k - 1)
                right = min(len(anchor_frames) - 1, k)
                lf, rf = int(anchor_frames[left]), int(anchor_frames[right])
                lr, rr = anchor_residuals[left], anchor_residuals[right]
                correction = np.array([np.interp(frame, anchor_frames, anchor_residuals[:, j]) for j in range(2)])
                pred = track.iloc[frame + proxy_shift][["X", "Y"]].to_numpy(float)
                gt = np.array([x, y], float)
                raw = float(np.linalg.norm(pred - gt))
                corrected = float(np.linalg.norm(pred + correction - gt))
                before = track.iloc[max(0, frame + proxy_shift - 1)][["X", "Y"]].to_numpy(float)
                after = track.iloc[min(len(track) - 1, frame + proxy_shift + 1)][["X", "Y"]].to_numpy(float)
                denom = np.linalg.norm(lr) * np.linalg.norm(rr)
                cosine = float(np.dot(lr, rr) / denom) if denom else 0.0
                features = [np.linalg.norm(correction), frame - lf, rf - frame, rf - lf,
                            np.linalg.norm(lr), np.linalg.norm(rr), np.linalg.norm(lr - rr), cosine,
                            np.linalg.norm(pred - before), np.linalg.norm(after - 2 * pred + before),
                            float(track.iloc[frame + proxy_shift].Confidence)]
                output.append({"uid": uid, "segment": f"{uid}:{fold}", "frame": frame,
                               "sport": sport, "match": clip["match_id"], "split": split_of[uid], "features": features,
                               "raw": raw, "corrected": corrected,
                               "label": int(corrected < raw)})
    return output


def viterbi(probabilities, transition, prior):
    emission = np.log(np.clip(np.stack([1 - probabilities, probabilities], axis=1), 1e-9, 1)) - np.log(prior)
    scores = np.empty_like(emission)
    previous = np.zeros_like(emission, dtype=int)
    scores[0] = np.log(prior) + emission[0]
    log_transition = np.log(transition)
    for t in range(1, len(emission)):
        choices = scores[t - 1, :, None] + log_transition
        previous[t] = np.argmax(choices, axis=0)
        scores[t] = emission[t] + np.max(choices, axis=0)
    path = np.empty(len(emission), dtype=int)
    path[-1] = int(np.argmax(scores[-1]))
    for t in range(len(path) - 2, -1, -1):
        path[t] = previous[t + 1, path[t + 1]]
    return path


def summarize(items):
    clips = defaultdict(lambda: defaultdict(list))
    matches = defaultdict(lambda: defaultdict(list))
    for item in items:
        for key in ("raw", "corrected", "stateless", "stateful"):
            clips[item["uid"]][key].append(item[key])
            matches[(item["sport"], item["match"])][key].append(item[key])
    return {"clips": len(clips), "rows": len(items),
            "matches": len(matches),
            "clip_macro_px": {key: float(np.mean([np.mean(c[key]) for c in clips.values()]))
                              for key in ("raw", "corrected", "stateless", "stateful")},
            "match_macro_px": {key: float(np.mean([np.mean(c[key]) for c in matches.values()]))
                               for key in ("raw", "corrected", "stateless", "stateful")},
            "error_at_least_50px_rows": {key: sum(item[key] >= 50 for item in items)
                                         for key in ("raw", "corrected", "stateless", "stateful")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-shift", type=int, choices=(0, 1), default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = rows(args.proxy_shift)
    train = [r for r in data if r["split"] != "test"]
    test = [r for r in data if r["split"] == "test"]
    if args.proxy_shift == 0:
        assert len(train) == 50094 and len(test) == 5148
    model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
                                           l2_regularization=1, random_state=42)
    model.fit(np.asarray([r["features"] for r in train]), np.asarray([r["label"] for r in train]))
    labels_by_segment = defaultdict(list)
    for row in train:
        labels_by_segment[row["segment"]].append(row["label"])
    counts = np.ones((2, 2))
    for values in labels_by_segment.values():
        for before, after in zip(values, values[1:]):
            counts[before, after] += 1
    transition = counts / counts.sum(axis=1, keepdims=True)
    p_one = float(np.mean([r["label"] for r in train]))
    prior = np.array([1 - p_one, p_one])
    probability = model.predict_proba(np.asarray([r["features"] for r in test]))[:, 1]
    by_segment = defaultdict(list)
    for i, row in enumerate(test):
        row["stateless"] = row["corrected"] if probability[i] >= 0.5 else row["raw"]
        by_segment[row["segment"]].append(i)
    for indices in by_segment.values():
        path = viterbi(probability[indices], transition, prior)
        for i, choice in zip(indices, path):
            test[i]["stateful"] = test[i]["corrected"] if choice else test[i]["raw"]
    result = {"protocol": ("racketvision_shifted_anchor_router_reaudit_freeze_2026-09-24.json"
                           if args.proxy_shift else "racketvision_stateful_router_pilot_freeze_2026-09-23.json"),
              "proxy_shift": args.proxy_shift,
              "train_rows": len(train), "test_rows": len(test),
              "transition": transition.tolist(), "training_state_prior": prior.tolist(),
              "overall": summarize(test),
              "by_sport": {sport: summarize([r for r in test if r["sport"] == sport])
                           for sport in ("badminton", "tabletennis", "tennis")}}
    (args.output or OUT).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
