"""Fit a tiny GT-free score rule on public train matches; check one held-out prefix."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.eval_balltrack_direct_threshold import score


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
DEV = ("match2_002", "match3_001", "match4_002", "match5_002", "match7_001")
HOLDOUT = "match8_002"
OUT = ROOT / "balltrack_blurball_score_selector.json"


def main():
    source = json.loads((ROOT / "balltrack_blurball_train_oracle.json").read_text())
    clips = {}
    for name in (*DEV, HOLDOUT):
        bb = json.loads((ROOT / f"{name}_blurball_eval.json").read_text())
        predictions = {p["frame"]: p for p in bb["predictions"]}
        rows = []
        for item in source["clips"][name]["details"]:
            p = predictions[item["frame"]]
            assert bool(p["visible"]) == (item["blurball"] is not None)
            row = {"Visibility": int(item["gt_visible"]), "X": item["gt"][0], "Y": item["gt"][1]}
            rows.append((row, item["balltrack"], item["blurball"], p["score"]))
        clips[name] = rows

    def evaluate(names, rule):
        per_clip, pooled, switches = {}, [], 0
        for name in names:
            entries = []
            for row, bt, bb, conf in clips[name]:
                point = bt
                if rule is not None and bt is not None and bb is not None:
                    dist = math.dist(bt, bb)
                    threshold, direction, min_distance = rule
                    allowed = conf >= threshold if direction == "ge" else conf <= threshold
                    if dist >= min_distance and allowed:
                        point = bb
                        switches += 1
                entries.append((row, point))
            per_clip[name] = score(entries)
            pooled.extend(entries)
        return {"macro_f1": sum(v["f1"] for v in per_clip.values()) / len(names),
                "pooled": score(pooled), "per_clip": per_clip, "switches": switches}

    baseline_dev = evaluate(DEV, None)
    candidates = []
    for d in (0, 8, 16, 32):
        for s in (10, 20, 30, 50, 100):
            for direction in ("ge", "le"):
                rule = (s, direction, d)
                result = evaluate(DEV, rule)
                candidates.append((rule, result))
    best_rule, best_dev = max(
        candidates,
        key=lambda pair: (pair[1]["macro_f1"], -pair[1]["switches"], pair[0][2],
                          pair[0][0] if pair[0][1] == "ge" else -pair[0][0], pair[0][1] == "ge"),
    )
    chosen = best_rule if best_dev["macro_f1"] > baseline_dev["macro_f1"] + 1e-12 else None
    report = {"development_prefixes": list(DEV), "holdout_prefix": HOLDOUT,
              "baseline_dev": baseline_dev, "best_dev_rule": best_rule,
              "best_dev": best_dev, "chosen_rule": chosen,
              "chosen_dev": evaluate(DEV, chosen),
              "baseline_holdout": evaluate((HOLDOUT,), None),
              "chosen_holdout": evaluate((HOLDOUT,), chosen),
              "grid": [{"rule": rule, "macro_f1": result["macro_f1"],
                        "switches": result["switches"]} for rule, result in candidates]}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "grid"}, indent=2))


if __name__ == "__main__":
    main()
