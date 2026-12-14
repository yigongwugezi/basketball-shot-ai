"""Score an author-frozen CrossLSTM on its released PKL and sparse human labels."""

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCALE = np.array([1920.0, 1080.0], np.float32)


class BallTrajectoryDataset:
    """Compatibility shell for the author's builder pickles."""

    def __init__(self, samples=None, **_):
        self.samples = samples or []


def key(a):
    return np.round(np.asarray(a, dtype=np.float32), 5).tobytes()


def macro(errors):
    return float(np.mean([np.mean(e) for e in errors.values()])) if errors else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pkl", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sport", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.code))
    from model.cross_lstm import TrajectoryPredictorLSTMAttention

    with a.pkl.open("rb") as stream:
        data = pickle.load(stream)
    samples = data["test_samples"]
    history_len = len(samples[0]["history"])
    future_len = len(samples[0]["future"])
    span = history_len + future_len
    assert all(len(s["history"]) == history_len and len(s["future"]) == future_len for s in samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrajectoryPredictorLSTMAttention(pred_len=future_len, embed_dim=64,
                                             lstm_hidden_size=512, lstm_num_layers=2,
                                             nhead=4, dropout=.1, min_loss_weight=.5).to(device)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(samples), 512):
            batch = samples[start:start+512]
            ball = torch.from_numpy(np.stack([s["history"] for s in batch]).astype(np.float32)).to(device)
            racket = torch.from_numpy(np.stack([s["history_rkt"] for s in batch]).astype(np.float32)).to(device)
            preds.append(model._forward(ball, racket).cpu().numpy())
    pred = np.concatenate(preds)
    truth = np.stack([s["future"] for s in samples]).astype(np.float32)
    delta = np.linalg.norm((pred-truth)*SCALE, axis=-1)
    full = {"samples": len(samples), "pseudo_ADE_px": float(delta.mean()), "pseudo_FDE_px": float(delta[:, -1].mean())}

    info = json.loads((a.root / "annotations/dataset_info.json").read_text())
    test_uids = set(map(int, info["splits"]["test"]))
    test_clips = {(c["sport"], c["match_id"], c["round_id"]): int(c["clip_uid"])
                  for c in info["clips"] if int(c["clip_uid"]) in test_uids and c["sport"] == a.sport}
    labels = {}
    csv_cache = {}
    index_cache = {}
    counts = defaultdict(int)
    errors = {m: {lag: defaultdict(list) for lag in (0, -1)}
              for m in ("crosslstm", "last_position", "constant_velocity_1")}
    clip_errors = {m: {lag: defaultdict(list) for lag in (0, -1)}
                   for m in errors}
    paired_errors = {m: {"naive": defaultdict(list), "corrected": defaultdict(list)} for m in errors}
    proxy_errors = {m: [] for m in errors}
    for j, sample in enumerate(samples):
        match_key = (str(sample["sport"]), str(sample["match"]), str(sample["sequence"]))
        if match_key not in test_clips:
            continue
        counts["pkl_rows_in_official_test_clips"] += 1
        uid = test_clips[match_key]
        if uid not in labels:
            ann = json.loads((a.root / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
            labels[uid] = {int(f): v["ball"] for f, v in ann.items()}
        if match_key not in csv_cache:
            sport, match, rnd = match_key
            xy = pd.read_csv(a.root / sport / "interp_ball" / match / rnd / "results.csv")[["X", "Y"]].to_numpy(np.float32) / SCALE
            csv_cache[match_key] = xy
            lookup = defaultdict(list)
            for start in range(len(xy)-span+1):
                lookup[key(xy[start:start+span])].append(start)
            index_cache[match_key] = lookup
        window = np.concatenate((sample["history"], sample["future"]), axis=0)
        candidates = [s for s in index_cache[match_key].get(key(window), [])
                      if np.allclose(window, csv_cache[match_key][s:s+span], atol=1e-7, rtol=0)]
        if len(candidates) != 1:
            counts["unmatched" if not candidates else "ambiguous"] += 1
            continue
        abs_start = candidates[0]
        counts["unique_mapped"] += 1
        history = np.asarray(sample["history"], np.float32)
        candidates_pred = {
            "crosslstm": pred[j],
            "last_position": np.repeat(history[-1:], future_len, axis=0),
            "constant_velocity_1": np.stack([history[-1]+(k+1)*(history[-1]-history[-2]) for k in range(future_len)])
        }
        for name, forecast in candidates_pred.items():
            proxy_errors[name].append(float(np.linalg.norm((forecast-truth[j])*SCALE, axis=-1).mean()))
            for step in range(future_len-1):
                physical_frame = abs_start + history_len + step
                anchor = labels[uid].get(physical_frame)
                if anchor is None or not int(anchor[0]):
                    continue
                target = np.asarray(anchor[1:3], np.float32)
                match_name = str(sample["match"])
                paired_errors[name]["naive"][match_name].append(float(np.linalg.norm(forecast[step]*SCALE-target)))
                paired_errors[name]["corrected"][match_name].append(float(np.linalg.norm(forecast[step+1]*SCALE-target)))
            for step in range(future_len):
                row = abs_start+history_len+step
                for lag in (0, -1):
                    label = labels[uid].get(row+lag)
                    if label is None or not int(label[0]):
                        continue
                    error = float(np.linalg.norm(forecast[step]*SCALE - np.asarray(label[1:3], np.float32)))
                    errors[name][lag][str(sample["match"])].append(error)
                    clip_errors[name][lag][str(uid)].append(error)
    scores = {}
    for name in errors:
        scores[name] = {"mapped_sample_pseudo_ADE_px": float(np.mean(proxy_errors[name])), "human": {}}
        for lag in (0, -1):
            groups = errors[name][lag]
            scores[name]["human"][str(lag)] = {"anchor_occurrences": sum(map(len, groups.values())),
                                                 "matches": len(groups), "match_macro_px": macro(groups),
                                                 "clips": len(clip_errors[name][lag]),
                                                 "clip_macro_px": macro(clip_errors[name][lag])}
        first = paired_errors[name]["naive"]
        second = paired_errors[name]["corrected"]
        assert first.keys() == second.keys() and all(len(first[k]) == len(second[k]) for k in first)
        scores[name]["paired_same_human_anchor"] = {
            "anchor_occurrences": sum(map(len, first.values())), "matches": len(first),
            "naive_match_macro_px": macro(first), "corrected_match_macro_px": macro(second),
            "matches_corrected_better": int(sum(np.mean(second[k]) < np.mean(first[k]) for k in first)),
            "matches_naive_better": int(sum(np.mean(second[k]) > np.mean(first[k]) for k in first)),
            "per_match": {k: {"anchor_occurrences": len(first[k]),
                              "naive_mean_px": float(np.mean(first[k])),
                              "corrected_mean_px": float(np.mean(second[k]))} for k in sorted(first)}}
    result = {"protocol": "racketvision_official_crosslstm_multisport_freeze_2026-09-24.json" if a.sport != "tennis" else "racketvision_official_crosslstm_tennis_freeze_2026-09-24.json",
              "sport": a.sport, "history_len": history_len, "future_len": future_len,
              "checkpoint_epoch": ckpt.get("meta", {}).get("epoch"),
              "released_pkl_test": full, "mapping_counts": dict(counts), "scores": scores,
              "human_lag_key": "0 means label at same CSV row; -1 means physical frame one earlier than CSV row"}
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
