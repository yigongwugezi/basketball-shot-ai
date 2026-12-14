"""One-seed source-isolated CrossLSTM with a frozen racket-jump hold rule."""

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


def hold_jumps(ball, racket):
    """Causally hold first-racket keypoints when a >300px jump lacks ball motion."""
    repaired = racket.copy()
    held = 0
    for step in range(1, racket.shape[1]):
        before = repaired[:, step - 1].reshape(-1, 5, 2)
        current = racket[:, step].reshape(-1, 5, 2)
        before_ok = np.any(before != 0, axis=2)
        current_ok = np.any(current != 0, axis=2)
        before_center = np.sum(before * before_ok[..., None], axis=1) / np.maximum(before_ok.sum(1)[:, None], 1)
        current_center = np.sum(current * current_ok[..., None], axis=1) / np.maximum(current_ok.sum(1)[:, None], 1)
        jump = np.linalg.norm((current_center - before_center) * SCALE, axis=1) > 300
        ball_still = np.linalg.norm((ball[:, step] - ball[:, step - 1]) * SCALE, axis=1) < 100
        keep = (before_ok.sum(1) >= 3) & (current_ok.sum(1) >= 3) & jump & ball_still
        repaired[keep, step] = repaired[keep, step - 1]
        held += int(keep.sum())
    return repaired, held


def main():
    parser = argparse.ArgumentParser()
    for arg in ("code", "root", "pkl", "output"):
        parser.add_argument(f"--{arg}", required=True)
    parser.add_argument("--sport", required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.code)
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
    raw_racket = np.stack([s["history_rkt"] for s in samples]).astype(np.float32)
    repaired_racket, held = hold_jumps(np.stack([s["history"] for s in samples]).astype(np.float32), raw_racket)
    assert repaired_racket.shape == raw_racket.shape and np.isfinite(repaired_racket).all()
    racket = torch.from_numpy(repaired_racket).to(device)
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
    results = {"protocol": "racketvision_racket_jump_hold_freeze_2026-09-24.json",
               "sport": args.sport,
               "source": "released PKL filtered by official match split",
               "windows": {k: len(v) for k, v in split_idx.items()},
               "held_window_steps": held, "models": {}}
    for name, cls in (("jump_hold", TrajectoryPredictorLSTMAttention),):
        torch.manual_seed(42)
        kw = dict(pred_len=future_len, embed_dim=64, lstm_hidden_size=512,
                  lstm_num_layers=2, nhead=4, dropout=.1, min_loss_weight=.5)
        model = cls(**kw).to(device)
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
        results["models"][name] = {"selected_epoch": best_epoch, "val_pseudo_ADE_px": best,
                                     "alpha": float(model.alpha.detach().item())}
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
    human_errors = {name: defaultdict(list) for name in predictions}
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
        for step in range(future_len):
            physical_frame = start + history_len + step - 1
            anchor = labels[clip_uid].get(physical_frame)
            if anchor is None or not int(anchor[0]):
                continue
            target = np.asarray(anchor[1:3], np.float32)
            for name, pred in predictions.items():
                human_errors[name][key[1]].append(float(np.linalg.norm(pred[j, step]*SCALE-target)))
    results["mapped_test_windows"] = mapped
    for name, groups in human_errors.items():
        results["models"][name]["human"] = {
            "match_macro_px": macro(groups), "matches": len(groups),
            "anchor_occurrences": sum(map(len, groups.values())),
            "per_match": {k: float(np.mean(v)) for k, v in sorted(groups.items())}}
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: {x: v for x, v in m.items() if x != "human"}
                      | {"human_match_macro_px": m["human"]["match_macro_px"]}
                      for k, m in results["models"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
