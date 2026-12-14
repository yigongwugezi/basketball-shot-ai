"""Oracle ceiling for spatial hypotheses already produced by frozen interventions."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.features.read_text(encoding="utf-8"))["results"]
    matches = {}
    for game in sorted({row["game"] for row in rows}):
        selected = [row for row in rows if row["game"] == game]
        raw = sum(row["safe"] for row in selected)
        oracle = 0
        rescued = 0
        source_rescues = {"counterfactual": 0, "tta": 0}
        for row in selected:
            success = bool(row["safe"])
            if row["visible"]:
                gt = np.asarray(row["gt_xy"])
                counterfactual = np.linalg.norm(np.asarray(row["counterfactual_argmax_xy"]) - gt) <= 10
                tta = np.linalg.norm(np.asarray(row["tta_flip_argmax_xy"]) - gt) <= 10
                if not success:
                    source_rescues["counterfactual"] += int(counterfactual)
                    source_rescues["tta"] += int(tta)
                success = success or counterfactual or tta
            oracle += int(success)
            rescued += int(success and not row["safe"])
        matches[game] = {"samples": len(selected), "raw_safe": raw,
                         "oracle_safe": oracle, "rescued": rescued,
                         "raw_failures": len(selected) - raw,
                         "rescue_fraction_of_raw_failures": rescued / (len(selected) - raw),
                         "source_rescues_not_exclusive": source_rescues}
    raw = sum(item["raw_safe"] for item in matches.values())
    oracle = sum(item["oracle_safe"] for item in matches.values())
    failures = sum(item["raw_failures"] for item in matches.values())
    rescued = oracle - raw
    result = {"protocol": "NATURAL_MULTI_HYPOTHESIS_CEILING_FREEZE_2026-09-28.json",
              "samples": len(rows), "raw_safe": raw, "oracle_safe": oracle,
              "rescued": rescued, "raw_failures": failures,
              "rescue_fraction_of_raw_failures": rescued / failures,
              "matches_with_rescue": f"{sum(item['rescued'] > 0 for item in matches.values())}/4",
              "matches": matches}
    result["decision"] = ("CONTINUE" if result["rescue_fraction_of_raw_failures"] >= .1
                           and result["matches_with_rescue"] in ("3/4", "4/4") else "STOP")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
