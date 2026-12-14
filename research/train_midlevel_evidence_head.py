"""Train frozen-feature evidence heads under clean-plus-unseen-corruption splits."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate_residual_counterfactual_blend import aurc


def matrix(rows, representation):
    full = np.asarray([row["mid_full"] for row in rows], dtype=np.float32)
    counterfactual = np.asarray([row["mid_counterfactual"] for row in rows], dtype=np.float32)
    if representation == "absolute_difference":
        return np.abs(full - counterfactual)
    return np.concatenate((full, counterfactual, full - counterfactual,
                           np.abs(full - counterfactual)), axis=1)


def train_head(rows, held_out, device, representation):
    fit = [row for row in rows if row["variant"] != held_out]
    x = matrix(fit, representation)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    x = torch.from_numpy((x - mean) / scale).to(device)
    y = torch.tensor([row["safe"] for row in fit], dtype=torch.float32, device=device)
    groups = defaultdict(list)
    for index, row in enumerate(fit):
        groups[(row["game"], row["clip"], row["frame"])].append(index)
    pairs = [(positive, negative) for indices in groups.values()
             for positive in indices for negative in indices
             if fit[positive]["safe"] and not fit[negative]["safe"]]
    pair_index = torch.tensor(pairs, dtype=torch.long, device=device)
    torch.manual_seed(0)
    head = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    positive_weight = (1 - y.mean()) / y.mean().clamp_min(1e-6)
    for _ in range(100):
        logits = head(x).squeeze(1)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y, pos_weight=positive_weight)
        if len(pair_index):
            loss = loss + .25 * nn.functional.softplus(
                -(logits[pair_index[:, 0]] - logits[pair_index[:, 1]])).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return head.eval(), mean, scale, float(loss.detach()), len(pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representation", choices=("all", "absolute_difference"), default="all")
    args = parser.parse_args()
    rows = json.loads(args.features.read_text(encoding="utf-8"))["results"]
    train = [row for row in rows if row["split"] == "train"]
    development = [row for row in rows if row["split"] == "development"]
    variants = sorted({row["variant"] for row in rows} - {"clean"})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for variant in variants:
        head, mean, scale, loss, pairs = train_head(train, variant, device, args.representation)
        test = [row for row in development if row["variant"] in ("clean", variant)]
        x = torch.from_numpy((matrix(test, args.representation) - mean) / scale).to(device)
        with torch.inference_mode():
            probability = torch.sigmoid(head(x).squeeze(1)).cpu().numpy()
        labels = np.asarray([row["safe"] for row in test], dtype=int)
        raw = np.asarray([row["heatmap_max"] for row in test])
        score = raw + .85 * (probability - raw) * (1 - raw)
        raw_aurc, model_aurc = aurc(labels, raw), aurc(labels, score)
        results[variant] = {"samples": len(test), "training_loss": loss,
                            "training_pairs": pairs, "raw_aurc": raw_aurc,
                            "model_aurc": model_aurc, "delta": model_aurc - raw_aurc}
        print(variant, results[variant], flush=True)
    deltas = [row["delta"] for row in results.values()]
    output = {"protocol": "MIDLEVEL_EVIDENCE_HEAD_FREEZE_2026-09-27.json",
              "device": device, "train_cases": len(train),
              "representation": args.representation,
              "development_cases": len(development), "by_unseen_corruption": results,
              "macro_aurc_delta": float(np.mean(deltas)),
              "corruptions_improved": sum(delta < 0 for delta in deltas),
              "corruptions_tested": len(deltas)}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
