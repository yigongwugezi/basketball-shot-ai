"""Leave-one-match-out diagnosis using only released natural-loss labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_residual_counterfactual_blend import aurc
from evaluate_tracknet_selector_transfer import estimators, features


SETTINGS = {"uncertainty": (.85, 3), "tta": (1.0, 1), "counterfactual": (.85, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.data.read_text(encoding="utf-8"))["results"]
    output = {}
    for name, (alpha, power) in SETTINGS.items():
        matches = {}
        for match in sorted({row["game"] for row in rows}):
            train = [row for row in rows if row["game"] != match]
            test = [row for row in rows if row["game"] == match]
            model = estimators()["shallow_boosted"].fit(
                features(train, name), np.asarray([row["safe"] for row in train]))
            probability = model.predict_proba(features(test, name))[:, 1]
            labels = np.asarray([row["safe"] for row in test], dtype=int)
            raw = np.asarray([row["heatmap_max"] for row in test])
            score = raw + alpha * (probability - raw) * (1 - raw) ** power
            raw_value, model_value = aurc(labels, raw), aurc(labels, score)
            matches[match] = {"samples": len(test), "raw_aurc": raw_value,
                              "model_aurc": model_value, "delta": model_value - raw_value}
        deltas = [result["delta"] for result in matches.values()]
        output[name] = {"by_held_out_match": matches,
                        "macro_aurc_delta": float(np.mean(deltas)),
                        "matches_improved": sum(delta < 0 for delta in deltas)}
    result = {"protocol": "NATURAL_LOSS_LEAVE_ONE_MATCH_FREEZE_2026-09-27.json",
              "samples": len(rows), "new_human_labels": 0, "results": output}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
