"""Fit one frozen direction gate on public development matches, then evaluate holdouts."""

import json
import sys
from collections import Counter
from math import dist
from pathlib import Path


ROOT = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
DEV_RV = (144, 151, 153, 154, 173)
HOLDOUT_RV = (140, 141, 142, 143, 145)
THRESHOLDS = (-3, -2, -1, -0.5, 0)


def rows(name):
    return json.loads((ROOT / f"motion_refinement_candidates_{name}.json").read_text())


def score(data, threshold):
    counts = Counter()
    accepted = 0
    for row in data:
        p = row["pred_xy"]
        projection = row["along_velocity_px"]
        if threshold is not None and projection is not None and projection <= threshold:
            p = row["candidate_xy"]
            accepted += 1
        gt = row["gt_xy"]
        if gt is None:
            counts["fp2" if p is not None else "tn"] += 1
        elif p is None:
            counts["fn"] += 1
        else:
            counts["tp" if dist(gt, p) < 4 else "fp1"] += 1
    tp = counts["tp"]
    denominator = 2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"]
    return {**dict(counts), "f1": 2 * tp / denominator if denominator else 0,
            "accepted": accepted, "n": len(data)}


mode = sys.argv[1]
if mode == "fit":
    train = rows("match7")
    external = {f"match{x}_000": rows(f"match{x}_000") for x in DEV_RV}
    scores = []
    for tau in THRESHOLDS:
        internal = score(train, tau)
        by_match = {name: score(data, tau) for name, data in external.items()}
        scores.append({"tau": tau, "match7": internal, "racketvision": by_match,
                       "racketvision_macro_f1": sum(v["f1"] for v in by_match.values()) / len(by_match)})
    baseline = score(train, None)["f1"]
    eligible = [item for item in scores if item["match7"]["f1"] >= baseline - 0.005]
    chosen = min(eligible, key=lambda item: (-item["racketvision_macro_f1"], item["tau"])) if eligible else None
    result = {"protocol": "Predeclared tau {-3,-2,-1,-.5,0}; match7 F1 >= direct-.005; maximize macro F1 on five previously viewed RacketVision val matches, tie more negative. Original-image <4px. Candidate computed without GT.",
              "match7_direct_f1": baseline, "candidates": scores, "chosen_tau": chosen["tau"] if chosen else None}
    out = ROOT / "motion_refinement_gate_fit.json"
elif mode == "holdout":
    fitted = json.loads((ROOT / "motion_refinement_gate_fit.json").read_text())
    tau = fitted["chosen_tau"]
    assert tau is not None
    units = {name: {"direct": score(rows(name), None), "gated": score(rows(name), tau)}
             for name in ("match10", *(f"match{x}_000" for x in HOLDOUT_RV))}
    result = {"protocol": "Frozen gate from match7 and five previously viewed RV matches; no holdout tuning; holdout match10 and five RV matches had prior individual-method summaries seen, so not fully blind.",
              "tau": tau, "units": units}
    out = ROOT / "motion_refinement_gate_holdout.json"
else:
    raise ValueError(mode)
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(out, result["chosen_tau"] if mode == "fit" else {k: (v["direct"]["f1"], v["gated"]["f1"]) for k, v in units.items()}, flush=True)
