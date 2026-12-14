"""Train on public tennis game7 and test selector transfer without target labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(rows, feature_set="counterfactual"):
    if feature_set == "raw":
        return np.asarray([[row["heatmap_max"]] for row in rows])
    if feature_set == "dual_confidence":
        return np.asarray([[row["heatmap_max"], row["counterfactual_heatmap_max"]]
                           for row in rows])
    if feature_set == "dual_disagreement":
        return np.asarray([[row["heatmap_max"], row["counterfactual_heatmap_max"],
                            np.log1p(row["full_counterfactual_disagreement_px"])]
                           for row in rows])
    if feature_set == "uncertainty":
        return np.asarray([[row["heatmap_max"], row["heatmap_normalized_entropy"],
                            row["heatmap_remote_peak_margin"],
                            np.log1p(row["heatmap_foreground_area"])]
                           for row in rows])
    if feature_set == "tta":
        return np.asarray([[row["heatmap_max"], row["tta_flip_heatmap_max"],
                            row["tta_flip_confidence_difference"],
                            np.log1p(row["tta_flip_disagreement_px"])]
                           for row in rows])
    if "current_heatmap_max" in rows[0]:
        output = [[row["heatmap_max"], row["current_heatmap_max"],
                   row["history_heatmap_max"],
                   np.log1p(row["current_history_disagreement_px"]),
                   np.log1p(row["fused_current_disagreement_px"]),
                   np.log1p(row["fused_history_disagreement_px"])]
                  for row in rows]
        if "mid_fused_norm" in rows[0]:
            keys = [f"mid_{mode}_norm" for mode in ("fused", "current", "history")]
            keys += [f"mid_{first}_{second}_{metric}"
                     for first, second in (("current", "history"), ("fused", "current"),
                                           ("fused", "history"))
                     for metric in ("cosine", "l1")]
            output = [base + [np.log1p(row[key]) if key.endswith(("norm", "l1")) else row[key]
                              for key in keys]
                      for base, row in zip(output, rows)]
        return np.asarray(output)
    return np.asarray([[row["heatmap_max"], row["counterfactual_heatmap_max"],
                        row["full_counterfactual_confidence_drop"],
                        np.log1p(row["full_counterfactual_disagreement_px"])]
                       for row in rows])


def labels(rows):
    return np.asarray([row.get("safe", not (row["variant"] == "out_of_view"
                                              or row["argmax_error_px"] > 10))
                       for row in rows], dtype=int)


def risk_coverage(y, score):
    order = np.argsort(-score, kind="stable")
    risk = np.cumsum(1 - y[order]) / np.arange(1, len(y) + 1)
    return {"aurc": float(risk.mean()),
            "risk_at_25pct": float(risk[round(len(risk) * .25) - 1]),
            "risk_at_50pct": float(risk[round(len(risk) * .50) - 1]),
            "risk_at_75pct": float(risk[round(len(risk) * .75) - 1]),
            "risk_at_100pct": float(risk[-1]),
            "safe_roc_auc": float(roc_auc_score(y, score))}


def held_out_corruption_metrics(y, raw, score, variants):
    by_variant, raw_aurcs, model_aurcs = {}, [], []
    for variant in np.unique(variants):
        take = variants == variant
        if len(np.unique(y[take])) < 2:
            by_variant[variant] = {"samples": int(take.sum()), "safe": int(y[take].sum()),
                                   "degenerate": True}
            continue
        raw_metrics = risk_coverage(y[take], raw[take])
        model_metrics = risk_coverage(y[take], score[take])
        by_variant[variant] = {"samples": int(take.sum()), "safe": int(y[take].sum()),
                               "raw": raw_metrics, "model": model_metrics,
                               "aurc_delta": model_metrics["aurc"] - raw_metrics["aurc"]}
        raw_aurcs.append(raw_metrics["aurc"])
        model_aurcs.append(model_metrics["aurc"])
    return {"by_held_out_corruption": by_variant,
            "macro_raw_aurc_non_degenerate": float(np.mean(raw_aurcs)),
            "macro_model_aurc_non_degenerate": float(np.mean(model_aurcs)),
            "macro_aurc_delta": float(np.mean(model_aurcs) - np.mean(raw_aurcs))}


def clean_plus_unseen_corruption(train, test, estimator, feature_set):
    x_train, y_train = features(train, feature_set), labels(train)
    x_test, y_test = features(test, feature_set), labels(test)
    train_variants = np.asarray([row["variant"] for row in train])
    test_variants = np.asarray([row["variant"] for row in test])
    pairs, deltas = {}, []
    for variant in sorted(set(test_variants) - {"clean"}):
        fit = train_variants != variant
        take = (test_variants == "clean") | (test_variants == variant)
        model = estimator.fit(x_train[fit], y_train[fit])
        score = model.predict_proba(x_test[take])[:, 1]
        raw_metrics = risk_coverage(y_test[take], x_test[take, 0])
        model_metrics = risk_coverage(y_test[take], score)
        delta = model_metrics["aurc"] - raw_metrics["aurc"]
        pairs[variant] = {"samples": int(take.sum()), "raw": raw_metrics,
                          "model": model_metrics, "aurc_delta": delta,
                          "scores": score.tolist(),
                          "test_indices": np.flatnonzero(take).tolist()}
        deltas.append(delta)
    return {"by_unseen_corruption": pairs, "macro_aurc_delta": float(np.mean(deltas)),
            "corruptions_improved": sum(delta < 0 for delta in deltas),
            "corruptions_tested": len(deltas)}


def estimators():
    return {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000)),
        "shallow_boosted": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=7, learning_rate=.05,
            min_samples_leaf=20, l2_regularization=1, random_state=0)}


def evaluate(train, test, feature_set):
    x_train, y_train = features(train, feature_set), labels(train)
    x_test, y_test = features(test, feature_set), labels(test)
    variants = np.asarray([row["variant"] for row in test])
    output = {"raw_heatmap": risk_coverage(y_test, x_test[:, 0])}
    for name, estimator in estimators().items():
        model = estimator.fit(x_train, y_train)
        score = model.predict_proba(x_test)[:, 1]
        output[name] = risk_coverage(y_test, score) | {"scores": score.tolist()}
        strict_score = np.zeros(len(test))
        train_variants = np.asarray([row["variant"] for row in train])
        for variant in np.unique(variants):
            fit = train_variants != variant
            take = variants == variant
            strict_model = estimators()[name].fit(x_train[fit], y_train[fit])
            strict_score[take] = strict_model.predict_proba(x_test[take])[:, 1]
        output[name + "_unseen_corruption"] = risk_coverage(y_test, strict_score) | {
            "scores": strict_score.tolist(),
            "pooled_warning": "scores come from different held-out-corruption models; use per-corruption and macro AURC",
            **held_out_corruption_metrics(y_test, x_test[:, 0], strict_score, variants)}
        output[name + "_clean_plus_unseen_corruption"] = clean_plus_unseen_corruption(
            train, test, estimators()[name], feature_set)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--additional-training", type=Path, action="append", default=[])
    parser.add_argument("--balance-sports", action="store_true")
    parser.add_argument("--features", choices=("raw", "dual_confidence", "dual_disagreement",
                                                "uncertainty", "tta", "counterfactual"),
                        default="counterfactual")
    parser.add_argument("--external", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.training.read_text(encoding="utf-8"))["results"]
    train = [row for row in source if row["split"] == "train"]
    development = [row for row in source if row["split"] == "development"]
    for path in args.additional_training:
        train.extend(json.loads(path.read_text(encoding="utf-8"))["results"])
    if args.balance_sports:
        for row in train:
            row.setdefault("sport", "tennis")
        buckets = {sport: [row for row in train if row["sport"] == sport]
                   for sport in sorted({row["sport"] for row in train})}
        target = max(map(len, buckets.values()))
        train = [rows[index % len(rows)] for rows in buckets.values() for index in range(target)]
    output = {
        "training": "TrackNet tennis game7 plus optional RacketVision train subsets; existing labels only",
        "development": "TrackNet tennis game9",
        "external": "RacketVision val: badminton, table tennis, tennis",
        "feature_order": (["full_peak", "current_peak", "history_peak",
                           "log1p_current_history_disagreement",
                           "log1p_fused_current_disagreement",
                           "log1p_fused_history_disagreement"]
                          if "current_heatmap_max" in train[0] else
                          ["full_peak", "previous_frame_counterfactual_peak",
                           "confidence_drop", "log1p_argmax_disagreement"]),
        "train_cases": len(train), "development_cases": len(development),
        "development_results": evaluate(train, development, args.features)}
    if args.features == "raw":
        output["feature_order"] = ["full_peak"]
    elif args.features == "dual_confidence":
        output["feature_order"] = ["full_peak", "previous_frame_counterfactual_peak"]
    elif args.features == "dual_disagreement":
        output["feature_order"] = ["full_peak", "previous_frame_counterfactual_peak",
                                   "log1p_argmax_disagreement"]
    elif args.features == "uncertainty":
        output["feature_order"] = ["full_peak", "normalized_entropy",
                                   "remote_peak_margin", "log1p_foreground_area"]
    elif args.features == "tta":
        output["feature_order"] = ["full_peak", "horizontal_flip_peak",
                                   "full_minus_flip_peak", "log1p_flip_disagreement"]
    if "mid_fused_norm" in train[0]:
        output["feature_order"] += [
            "mid_fused_norm", "mid_current_norm", "mid_history_norm",
            "mid_current_history_cosine", "mid_current_history_l1",
            "mid_fused_current_cosine", "mid_fused_current_l1",
            "mid_fused_history_cosine", "mid_fused_history_l1"]
    if args.external:
        external = json.loads(args.external.read_text(encoding="utf-8"))["results"]
        output["external_cases"] = len(external)
        output["external_results"] = evaluate(train, external, args.features)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    compact = {split: {name: {k: v for k, v in values.items() if k != "scores"}
                       for name, values in results.items()}
               for split, results in (("development", output["development_results"]),
                                      *( (("external", output["external_results"]),)
                                         if "external_results" in output else () ))}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
