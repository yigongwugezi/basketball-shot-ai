"""Nested leave-match-out audit of natural selector features and residual calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_residual_counterfactual_blend import aurc
from evaluate_tracknet_selector_transfer import estimators, features


def fit_predict(train, test, feature_set):
    model = estimators()["shallow_boosted"].fit(
        features(train, feature_set), np.asarray([row["safe"] for row in train]))
    return model.predict_proba(features(test, feature_set))[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.data.read_text(encoding="utf-8"))["results"]
    matches = sorted({row["game"] for row in rows})
    results = {}
    for feature_set in ("uncertainty", "tta", "counterfactual"):
        outer = {}
        for test_match in matches:
            train = [row for row in rows if row["game"] != test_match]
            test = [row for row in rows if row["game"] == test_match]
            inner_predictions = []
            for validation_match in sorted({row["game"] for row in train}):
                fit = [row for row in train if row["game"] != validation_match]
                validation = [row for row in train if row["game"] == validation_match]
                inner_predictions.append((validation, fit_predict(fit, validation, feature_set)))
            candidates = []
            for power in range(4):
                for alpha in np.linspace(0, 1, 11):
                    deltas = []
                    for validation, probability in inner_predictions:
                        labels = np.asarray([row["safe"] for row in validation], dtype=int)
                        raw = np.asarray([row["heatmap_max"] for row in validation])
                        score = raw + alpha * (probability - raw) * (1 - raw) ** power
                        deltas.append(aurc(labels, score) - aurc(labels, raw))
                    candidates.append((float(np.mean(deltas)), float(alpha), power))
            inner_delta, alpha, power = min(candidates)
            probability = fit_predict(train, test, feature_set)
            labels = np.asarray([row["safe"] for row in test], dtype=int)
            raw = np.asarray([row["heatmap_max"] for row in test])
            residual = raw + alpha * (probability - raw) * (1 - raw) ** power
            raw_value = aurc(labels, raw)
            outer[test_match] = {
                "samples": len(test), "selected_alpha": alpha, "selected_power": power,
                "inner_macro_delta": inner_delta, "raw_aurc": raw_value,
                "pure_selector_aurc": aurc(labels, probability),
                "pure_selector_delta": aurc(labels, probability) - raw_value,
                "nested_residual_aurc": aurc(labels, residual),
                "nested_residual_delta": aurc(labels, residual) - raw_value}
        pure = [row["pure_selector_delta"] for row in outer.values()]
        residual = [row["nested_residual_delta"] for row in outer.values()]
        results[feature_set] = {
            "by_outer_match": outer,
            "pure_selector_macro_delta": float(np.mean(pure)),
            "pure_selector_matches_improved": sum(value < 0 for value in pure),
            "nested_residual_macro_delta": float(np.mean(residual)),
            "nested_residual_matches_improved": sum(value < 0 for value in residual)}
    output = {"protocol": "NATURAL_SELECTOR_NESTED_CALIBRATION_FREEZE_2026-09-27.json",
              "samples": len(rows), "results": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
