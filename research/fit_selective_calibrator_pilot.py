"""Source-isolated linear calibration on zero-label corruption results."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
INPUT = HERE / "selective_localization_balltrack_corruption_pilot_2026-09-27.json"
OUTPUT = HERE / "selective_localization_calibrator_pilot_2026-09-27.json"


def risk_coverage(labels, scores):
    order = np.argsort(-scores)
    failures = 1 - labels[order]
    risks = np.cumsum(failures) / np.arange(1, len(failures) + 1)
    return {"aurc": float(risks.mean()),
            "risk_at_25pct": float(risks[round(len(risks) * .25) - 1]),
            "risk_at_50pct": float(risks[round(len(risks) * .50) - 1]),
            "risk_at_75pct": float(risks[round(len(risks) * .75) - 1]),
            "risk_at_100pct": float(risks[-1])}


def cross_validated_scores(features, labels, groups):
    scores = np.zeros(len(labels), dtype=float)
    coefficients = []
    for train, test in LeaveOneGroupOut().split(features, labels, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        model.fit(features[train], labels[train])
        scores[test] = model.predict_proba(features[test])[:, 1]
        coefficients.append(model[-1].coef_[0].tolist())
    return scores, coefficients


def cross_validated_model_scores(features, labels, groups, estimator):
    scores = np.zeros(len(labels), dtype=float)
    for train, test in LeaveOneGroupOut().split(features, labels, groups):
        model = clone(estimator).fit(features[train], labels[train])
        scores[test] = model.predict_proba(features[test])[:, 1]
    return scores


def compositional_scores(features, labels, groups, variants, estimator):
    scores = np.full(len(labels), np.nan)
    for group in sorted(set(groups)):
        for variant in sorted(set(variants)):
            test = np.flatnonzero((groups == group) & (variants == variant))
            if not len(test):
                continue
            train = np.flatnonzero((groups != group) & (variants != variant))
            assert len(set(labels[train])) == 2
            model = clone(estimator).fit(features[train], labels[train])
            scores[test] = model.predict_proba(features[test])[:, 1]
    assert not np.isnan(scores).any()
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    rows = source["results"]
    labels = np.asarray([not (row["variant"] == "out_of_view" or row["argmax_error_px"] > 10)
                         for row in rows], dtype=int)
    groups = np.asarray([row["video"] for row in rows])
    assert len(rows) > 0 and len(set(groups)) == 15 and 0 < labels.sum() < len(labels)

    feature_sets = {
        "temporal_only": np.asarray([[row["heatmap_max"]] for row in rows]),
        "dual_confidence": np.asarray([[row["heatmap_max"], row["appearance_heatmap_max"]]
                                       for row in rows]),
        "dual_plus_disagreement": np.asarray([
            [row["heatmap_max"], row["appearance_heatmap_max"],
             np.log1p(row["temporal_appearance_disagreement_px"])] for row in rows]),
    }
    if "temporal_heatmap_shape" in rows[0]:
        feature_sets["temporal_shape"] = np.asarray([
            [row["heatmap_max"], row["temporal_heatmap_shape"]["entropy"],
             row["temporal_heatmap_shape"]["second_peak_ratio"],
             np.log1p(row["temporal_heatmap_shape"]["half_peak_area_fraction"] * 1e6)]
            for row in rows])
        feature_sets["dual_shape"] = np.asarray([
            [row["heatmap_max"], row["appearance_heatmap_max"],
             row["temporal_heatmap_shape"]["entropy"],
             row["temporal_heatmap_shape"]["second_peak_ratio"],
             np.log1p(row["temporal_heatmap_shape"]["half_peak_area_fraction"] * 1e6),
             row["appearance_heatmap_shape"]["entropy"],
             row["appearance_heatmap_shape"]["second_peak_ratio"],
             np.log1p(row["appearance_heatmap_shape"]["half_peak_area_fraction"] * 1e6),
             np.log1p(row["temporal_appearance_disagreement_px"])] for row in rows])
    if "counterfactual_heatmap_max" in rows[0]:
        feature_sets["counterfactual"] = np.asarray([
            [row["heatmap_max"], row["counterfactual_heatmap_max"],
             row["full_counterfactual_confidence_drop"],
             np.log1p(row["full_counterfactual_disagreement_px"])]
            for row in rows])
        feature_sets["all_evidence"] = np.column_stack((
            feature_sets["dual_shape"],
            feature_sets["counterfactual"][:, 1:]))
    if "median_counterfactual_heatmap_max" in rows[0]:
        feature_sets["median_counterfactual"] = np.asarray([
            [row["heatmap_max"], row["median_counterfactual_heatmap_max"],
             row["full_median_counterfactual_confidence_drop"],
             np.log1p(row["full_median_counterfactual_disagreement_px"])]
            for row in rows])
        feature_sets["dual_counterfactual"] = np.column_stack((
            feature_sets["counterfactual"],
            feature_sets["median_counterfactual"][:, 1:]))
    results = {"raw_heatmap": {"risk_coverage": risk_coverage(labels, np.asarray(
        [row["heatmap_max"] for row in rows])),
        "safe_roc_auc": float(roc_auc_score(labels, [row["heatmap_max"] for row in rows]))}}
    for name, features in feature_sets.items():
        scores, coefficients = cross_validated_scores(features, labels, groups)
        results[name] = {"risk_coverage": risk_coverage(labels, scores),
                         "safe_roc_auc": float(roc_auc_score(labels, scores)),
                         "mean_coefficients": np.mean(coefficients, axis=0).tolist(),
                         "coefficient_sign_agreement": [float(abs(statistics.mean(c[i] > 0 for c in coefficients) - .5) * 2)
                                                        for i in range(features.shape[1])],
                         "oof_scores": scores.tolist()}
    sports = np.asarray([row["sport"] for row in rows])
    for base_name in ("temporal_shape", "dual_shape"):
        if base_name not in feature_sets:
            continue
        features, scores, coefficients = feature_sets[base_name], np.zeros(len(rows)), []
        for sport in sorted(set(sports)):
            subset = np.flatnonzero(sports == sport)
            sport_scores, sport_coefficients = cross_validated_scores(
                features[subset], labels[subset], groups[subset])
            scores[subset] = sport_scores
            coefficients.extend(sport_coefficients)
        results[base_name + "_per_sport"] = {
            "risk_coverage": risk_coverage(labels, scores),
            "safe_roc_auc": float(roc_auc_score(labels, scores)),
            "mean_coefficients": np.mean(coefficients, axis=0).tolist(),
            "oof_scores": scores.tolist()}
    if "dual_shape" in feature_sets:
        linear_dual_shape = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        nonlinear = {
            "shallow_boosted_dual_shape": HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=7, learning_rate=.05,
                min_samples_leaf=10, l2_regularization=1, random_state=0),
            "tiny_mlp_dual_shape": make_pipeline(
                StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0,
                                                max_iter=1000, early_stopping=True,
                                                random_state=0)),
        }
        for name, estimator in nonlinear.items():
            scores = cross_validated_model_scores(feature_sets["dual_shape"], labels, groups, estimator)
            results[name] = {"risk_coverage": risk_coverage(labels, scores),
                             "safe_roc_auc": float(roc_auc_score(labels, scores)),
                             "oof_scores": scores.tolist()}
        variants = np.asarray([row["variant"] for row in rows])
        for name, estimator in ({"linear_dual_shape": linear_dual_shape} | nonlinear).items():
            scores = compositional_scores(feature_sets["dual_shape"], labels, groups, variants, estimator)
            results[name + "_unseen_source_and_corruption"] = {
                "risk_coverage": risk_coverage(labels, scores),
                "safe_roc_auc": float(roc_auc_score(labels, scores)),
                "oof_scores": scores.tolist()}
    if "counterfactual" in feature_sets:
        estimator = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=7, learning_rate=.05,
            min_samples_leaf=10, l2_regularization=1, random_state=0)
        variants = np.asarray([row["variant"] for row in rows])
        counterfactual_sets = ["counterfactual", "all_evidence"]
        if "median_counterfactual" in feature_sets:
            counterfactual_sets += ["median_counterfactual", "dual_counterfactual"]
        for feature_name in counterfactual_sets:
            features = feature_sets[feature_name]
            scores = cross_validated_model_scores(features, labels, groups, estimator)
            results["shallow_boosted_" + feature_name] = {
                "risk_coverage": risk_coverage(labels, scores),
                "safe_roc_auc": float(roc_auc_score(labels, scores)),
                "oof_scores": scores.tolist()}
            scores = compositional_scores(features, labels, groups, variants, estimator)
            results["shallow_boosted_" + feature_name + "_unseen_source_and_corruption"] = {
                "risk_coverage": risk_coverage(labels, scores),
                "safe_roc_auc": float(roc_auc_score(labels, scores)),
                "oof_scores": scores.tolist()}

    output = {"protocol": args.output.name, "input": args.input.name,
              "split": "leave-one-video-out; five variants of an anchor always stay together",
              "safe_label": "temporal argmax error <=10px and not out_of_view",
              "samples": len(rows), "source_groups": len(set(groups)), "safe": int(labels.sum()),
              "failed": int((1 - labels).sum()), "results": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: value["risk_coverage"] | {"safe_roc_auc": value["safe_roc_auc"]}
                      for name, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
