"""Compare fixed selective scores on naturally visible/invisible hit frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluate_residual_counterfactual_blend import aurc
from evaluate_tracknet_selector_transfer import estimators, features


SETTINGS = {"uncertainty": (.85, 3), "tta": (1.0, 1), "counterfactual": (.85, 1)}


def diagnostics(labels, visible, score):
    order = np.argsort(-score, kind="stable")
    risk = np.cumsum(1 - labels[order]) / np.arange(1, len(labels) + 1)
    return {"safe_roc_auc": float(roc_auc_score(labels, score)),
            "visibility_roc_auc": float(roc_auc_score(visible, score)),
            "risk_at_25pct": float(risk[round(len(risk) * .25) - 1]),
            "risk_at_50pct": float(risk[round(len(risk) * .50) - 1]),
            "risk_at_75pct": float(risk[round(len(risk) * .75) - 1]),
            "mean_score_visible": float(score[visible == 1].mean()),
            "mean_score_invisible": float(score[visible == 0].mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--additional-training", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = [row for row in json.loads(args.training.read_text(encoding="utf-8"))["results"]
             if row["split"] == "train"]
    train.extend(json.loads(args.additional_training.read_text(encoding="utf-8"))["results"])
    for row in train:
        row.setdefault("sport", "tennis")
    buckets = {sport: [row for row in train if row["sport"] == sport]
               for sport in sorted({row["sport"] for row in train})}
    target = max(map(len, buckets.values()))
    train = [rows[index % len(rows)] for rows in buckets.values() for index in range(target)]
    test = json.loads(args.external.read_text(encoding="utf-8"))["results"]
    labels = np.asarray([row["safe"] for row in test], dtype=int)
    visible = np.asarray([row["visible"] for row in test], dtype=int)
    raw = np.asarray([row["heatmap_max"] for row in test])
    videos = np.asarray([row["video"] for row in test])
    matches = np.asarray([row["game"] for row in test])
    scores = {"raw": raw}
    for name, (alpha, power) in SETTINGS.items():
        model = estimators()["shallow_boosted"].fit(features(train, name),
                                                     np.asarray([row["safe"] for row in train]))
        probability = model.predict_proba(features(test, name))[:, 1]
        scores[name] = raw + alpha * (probability - raw) * (1 - raw) ** power
    raw_aurc = aurc(labels, raw)
    results = {}
    rng = np.random.default_rng(0)
    unique_videos = np.unique(videos)
    for name, score in scores.items():
        value = aurc(labels, score)
        result = {"aurc": value, "delta_vs_raw": value - raw_aurc,
                  **diagnostics(labels, visible, score), "per_match_delta_vs_raw": {
                      match: aurc(labels[matches == match], score[matches == match]) -
                      aurc(labels[matches == match], raw[matches == match])
                      for match in np.unique(matches)}}
        if name != "raw":
            boot = []
            for _ in range(args.bootstrap):
                sampled = rng.choice(unique_videos, len(unique_videos), replace=True)
                take = np.concatenate([np.flatnonzero(videos == video) for video in sampled])
                if len(np.unique(labels[take])) < 2:
                    continue
                boot.append(aurc(labels[take], score[take]) - aurc(labels[take], raw[take]))
            result["video_cluster_bootstrap_95pct"] = np.quantile(boot, [.025, .975]).tolist()
            result["probability_better"] = float(np.mean(np.asarray(boot) < 0))
        results[name] = result
    comparisons = {}
    for baseline in ("uncertainty", "tta"):
        boot = []
        for _ in range(args.bootstrap):
            sampled = rng.choice(unique_videos, len(unique_videos), replace=True)
            take = np.concatenate([np.flatnonzero(videos == video) for video in sampled])
            if len(np.unique(labels[take])) < 2:
                continue
            boot.append(aurc(labels[take], scores["counterfactual"][take]) -
                        aurc(labels[take], scores[baseline][take]))
        comparisons[f"counterfactual_minus_{baseline}"] = {
            "aurc_difference": results["counterfactual"]["aurc"] - results[baseline]["aurc"],
            "video_cluster_bootstrap_95pct": np.quantile(boot, [.025, .975]).tolist()}
    output = {"protocol": "PUBLIC_BADMINTON_NATURAL_LOSS_FREEZE_2026-09-27.json",
              "samples": len(test), "visible": sum(row["visible"] for row in test),
              "safe": int(labels.sum()), "train_cases_after_balancing": len(train),
              "results": results, "paired_comparisons": comparisons}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
