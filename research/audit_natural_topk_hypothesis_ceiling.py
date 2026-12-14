"""Top-k spatial candidate ceiling on frozen natural observation-loss rows."""

import argparse
import json
from pathlib import Path

import numpy as np


def success(row, keys, count):
    if not row["visible"]:
        return False
    gt = np.asarray(row["gt_xy"])
    return any(np.linalg.norm(np.asarray(xy) - gt) <= 10
               for key in keys for xy in row[key][:count])


def summarize(rows, keys, count):
    matches = {}
    for game in sorted({row["game"] for row in rows}):
        selected = [row for row in rows if row["game"] == game]
        misses = [row for row in selected if row["visible"] and not row["safe"]]
        rescued = sum(success(row, keys, count) for row in misses)
        matches[game] = {"visible_top1_misses": len(misses), "rescued": rescued,
                         "rescue_fraction": rescued / len(misses)}
    misses = sum(item["visible_top1_misses"] for item in matches.values())
    rescued = sum(item["rescued"] for item in matches.values())
    return {"visible_top1_misses": misses, "rescued": rescued,
            "rescue_fraction": rescued / misses,
            "matches_at_least_25pct": f"{sum(item['rescue_fraction'] >= .25 for item in matches.values())}/4",
            "matches": matches}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.features.read_text(encoding="utf-8"))["results"]
    result = {"protocol": "NATURAL_TOPK_HYPOTHESIS_CEILING_FREEZE_2026-09-28.json",
              "samples": len(rows), "curves": {}}
    for count in (1, 3, 5, 10):
        result["curves"][f"raw_top{count}"] = summarize(
            rows, ("raw_top10_argmax_xy",), count)
        result["curves"][f"three_branch_top{count}"] = summarize(
            rows, ("raw_top10_argmax_xy", "counterfactual_top10_argmax_xy",
                   "tta_top10_argmax_xy"), count)
    primary = (result["curves"]["raw_top5"], result["curves"]["three_branch_top3"])
    result["decision"] = ("CONTINUE" if any(item["rescue_fraction"] >= .25
                                              and item["matches_at_least_25pct"] in ("3/4", "4/4")
                                              for item in primary) else "STOP")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
