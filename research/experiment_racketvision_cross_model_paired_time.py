"""Compare two source-isolated author models on identical human anchors and time interpretations."""

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


SCALE = np.array([1920.0, 1080.0], np.float32)


class BallTrajectoryDataset:
    def __init__(self, samples=None, **_):
        self.samples = samples or []


def macro(groups):
    return float(np.mean([np.mean(values) for values in groups.values()]))


def main():
    parser = argparse.ArgumentParser()
    for arg in ("code", "root", "pkl", "output"):
        parser.add_argument(f"--{arg}", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    sys.path.insert(0, args.code)
    from model.lstm import TrajectoryPredictorLSTM
    from model.cross_lstm import TrajectoryPredictorLSTMAttention
    from model.loss import weighted_mse_loss

    root = Path(args.root)
    with Path(args.pkl).open("rb") as stream:
        data = pickle.load(stream)
    samples = data["train_samples"] + data["test_samples"]
    info = json.loads((root / "annotations/dataset_info.json").read_text())
    split_by_uid = {int(uid): split for split, ids in info["splits"].items() for uid in ids}
    uid_by_name = {(c["sport"], c["match_id"], c["round_id"]): int(c["clip_uid"])
                   for c in info["clips"]}
    uid = np.asarray([uid_by_name[(str(s["sport"]), str(s["match"]), str(s["sequence"]))]
                      for s in samples])
    split_idx = {split: np.asarray([i for i, u in enumerate(uid) if split_by_uid[int(u)] == split])
                 for split in ("train", "val", "test")}
    assert not set(uid[split_idx["train"]]) & set(uid[split_idx["test"]])
    history_len, future_len = len(samples[0]["history"]), len(samples[0]["future"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ball = torch.from_numpy(np.stack([s["history"] for s in samples]).astype(np.float32)).to(device)
    racket = torch.from_numpy(np.stack([s["history_rkt"] for s in samples]).astype(np.float32)).to(device)
    future = torch.from_numpy(np.stack([s["future"] for s in samples]).astype(np.float32)).to(device)
    del data
    train_idx = torch.as_tensor(split_idx["train"], dtype=torch.long, device=device)
    val_idx = torch.as_tensor(split_idx["val"], dtype=torch.long, device=device)
    test_idx = torch.as_tensor(split_idx["test"], dtype=torch.long, device=device)
    order_rng = np.random.default_rng(123)
    epoch_orders = [torch.as_tensor(order_rng.permutation(len(train_idx)), device=device)
                    for _ in range(20)]
    weights = torch.linspace(1., .5, future_len, device=device)
    predictions = {}
    results = {"protocol": "racketvision_cross_model_paired_time_freeze_2026-09-24.json",
               "source": "released tennis h20f5 PKL filtered by official match split",
               "windows": {k: len(v) for k, v in split_idx.items()}, "seed": args.seed,
               "models": {}}
    for name in ("crosslstm", "ball_only"):
        torch.manual_seed(args.seed)
        model = (TrajectoryPredictorLSTMAttention(
            pred_len=future_len, embed_dim=64, lstm_hidden_size=512,
            lstm_num_layers=2, nhead=4, dropout=.1, min_loss_weight=.5)
            if name == "crosslstm" else TrajectoryPredictorLSTM(
                mode="ball_only", pred_len=future_len, lstm_hidden_size=512,
                lstm_num_layers=2, lstm_dropout=.1, min_loss_weight=.5)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        best, best_epoch, best_state = float("inf"), None, None
        for epoch, order in enumerate(epoch_orders, 1):
            model.train()
            for positions in order.split(512):
                idx = train_idx[positions]
                optimizer.zero_grad(set_to_none=True)
                output = model._forward(ball[idx], racket[idx])
                loss = weighted_mse_loss(output, future[idx], weights)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_error = []
                for idx in val_idx.split(512):
                    prediction = model._forward(ball[idx], racket[idx])
                    val_error.append(torch.linalg.vector_norm(
                        (prediction-future[idx])*torch.as_tensor(SCALE, device=device), dim=-1).mean(dim=-1).cpu())
                val_ade = float(torch.cat(val_error).mean())
            if val_ade < best:
                best, best_epoch = val_ade, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(name, "epoch", epoch, "val_pseudo_ADE", round(val_ade, 4), flush=True)
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            predictions[name] = np.concatenate([
                model._forward(ball[idx], racket[idx]).cpu().numpy()
                for idx in test_idx.split(512)])
        results["models"][name] = {"selected_epoch": best_epoch, "val_pseudo_ADE_px": best}
        del model, optimizer, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    test_rows = split_idx["test"]
    truth = future[test_idx].cpu().numpy()
    labels, csv_cache, lookups = {}, {}, {}
    for name, pred in predictions.items():
        error = np.linalg.norm((pred-truth)*SCALE, axis=-1).mean(axis=-1)
        by_match = defaultdict(list)
        for j, sample_id in enumerate(test_rows):
            by_match[str(samples[sample_id]["match"])].append(float(error[j]))
        results["models"][name]["test_pseudo_ADE_px"] = float(np.mean(error))
        results["models"][name]["test_pseudo_match_macro_px"] = macro(by_match)
    human_errors = {name: {timing: defaultdict(list) for timing in ("nominal", "corrected")}
                    for name in predictions}
    mapped = 0
    for j, sample_id in enumerate(test_rows):
        sample = samples[sample_id]
        key = (str(sample["sport"]), str(sample["match"]), str(sample["sequence"]))
        clip_uid = int(uid[sample_id])
        if clip_uid not in labels:
            ann = json.loads((root / "annotations/clip_annot" / f"{clip_uid}.json").read_text())["annotation"]
            labels[clip_uid] = {int(f): v["ball"] for f, v in ann.items()}
        if key not in csv_cache:
            csv = pd.read_csv(root / key[0] / "interp_ball" / key[1] / key[2] / "results.csv")
            xy = csv[["X", "Y"]].to_numpy(np.float32) / SCALE
            csv_cache[key] = xy
            window_lookup = defaultdict(list)
            for start in range(len(xy)-history_len-future_len+1):
                window_lookup[np.round(xy[start:start+history_len+future_len], 5).tobytes()].append(start)
            lookups[key] = window_lookup
        window = np.concatenate([sample["history"], sample["future"]]).astype(np.float32)
        starts = [start for start in lookups[key].get(np.round(window, 5).tobytes(), [])
                  if np.allclose(window, csv_cache[key][start:start+history_len+future_len], atol=1e-7, rtol=0)]
        if len(starts) != 1:
            raise ValueError((key, len(starts)))
        mapped += 1
        start = starts[0]
        for step in range(future_len-1):
            anchor = labels[clip_uid].get(start + history_len + step)
            if anchor is None or not int(anchor[0]):
                continue
            target = np.asarray(anchor[1:3], np.float32)
            for name, pred in predictions.items():
                human_errors[name]["nominal"][key[1]].append(
                    float(np.linalg.norm(pred[j, step]*SCALE-target)))
                human_errors[name]["corrected"][key[1]].append(
                    float(np.linalg.norm(pred[j, step+1]*SCALE-target)))
    results["mapped_test_windows"] = mapped
    keys = set(human_errors["crosslstm"]["nominal"])
    assert keys == set(human_errors["ball_only"]["nominal"])
    for name, timing_groups in human_errors.items():
        results["models"][name]["human"] = {}
        for timing, groups in timing_groups.items():
            assert set(groups) == keys
            results["models"][name]["human"][timing] = {
                "match_macro_px": macro(groups), "matches": len(groups),
                "anchor_occurrences": sum(map(len, groups.values())),
                "per_match": {k: {"mean_px": float(np.mean(v)), "occurrences": len(v)}
                              for k, v in sorted(groups.items())}}
    pair_gaps = {}
    for timing in ("nominal", "corrected"):
        pair_gaps[timing] = {
            k: float(np.mean(human_errors["ball_only"][timing][k]) -
                     np.mean(human_errors["crosslstm"][timing][k])) for k in sorted(keys)}
    results["comparison"] = {
        "gap_definition": "ball_only minus crosslstm, positive favors crosslstm",
        "match_macro_gap_px": {timing: float(np.mean(list(gaps.values())))
                               for timing, gaps in pair_gaps.items()},
        "per_match_gap_px": pair_gaps,
        "match_sign_flips": sum(pair_gaps["nominal"][k] * pair_gaps["corrected"][k] < 0
                                for k in keys),
        "nominal_crosslstm_wins": sum(v > 0 for v in pair_gaps["nominal"].values()),
        "corrected_crosslstm_wins": sum(v > 0 for v in pair_gaps["corrected"].values())}
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"models": {k: {"epoch": m["selected_epoch"],
                                         "nominal": m["human"]["nominal"]["match_macro_px"],
                                         "corrected": m["human"]["corrected"]["match_macro_px"]}
                                  for k, m in results["models"].items()},
                      "comparison": {k: v for k, v in results["comparison"].items()
                                     if k != "per_match_gap_px"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
