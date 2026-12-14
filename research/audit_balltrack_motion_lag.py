"""GT-only diagnostic of signed localization error along a stable ball trajectory."""

import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
INPUTS = ("balltrack_dark_decode.json", "balltrack_dark_decode_extra.json", "balltrack_dark_holdout.json")
OUTPUT = ROOT / "balltrack_motion_lag_train_audit.json"


def diagnostic(details):
    visible = [row for row in details if row["gt"][0]]
    rows = []
    for prev, item, nxt in zip(visible, visible[1:], visible[2:]):
        if item["official"] is None:
            continue
        a = [(item["gt"][j] - prev["gt"][j]) / (item["frame"] - prev["frame"]) for j in (1, 2)]
        b = [(nxt["gt"][j] - item["gt"][j]) / (nxt["frame"] - item["frame"]) for j in (1, 2)]
        na, nb = math.hypot(*a), math.hypot(*b)
        if min(na, nb) < 1 or (a[0] * b[0] + a[1] * b[1]) / (na * nb) < 0.5:
            continue
        velocity = [(a[j] + b[j]) / 2 for j in (0, 1)]
        norm = math.hypot(*velocity)
        error = [item["official"][j] - item["gt"][j + 1] for j in (0, 1)]
        rows.append({"frame": item["frame"], "signed_along_px": round(sum(error[j] * velocity[j] for j in (0, 1)) / norm, 3),
                     "error_px": round(math.hypot(*error), 3), "speed_px_per_frame": round(norm, 3),
                     "neighbor_gaps": [item["frame"] - prev["frame"], nxt["frame"] - item["frame"]]})
    return rows


def summary(rows):
    if not rows:
        return {"n": 0}
    signed = [row["signed_along_px"] for row in rows]
    bad = [row["signed_along_px"] for row in rows if row["error_px"] >= 4]
    return {"n": len(rows), "median_along_px": median(signed), "fraction_lagging": sum(x < 0 for x in signed) / len(signed),
            "n_4px_errors": len(bad), "median_along_4px_errors": median(bad) if bad else None}


def main():
    report = {"protocol": "GT central direction for diagnostic only; stable two-sided motion cosine>=0.5, each speed>=1px/frame; train matches, not executable correction",
              "matches": {}}
    for filename in INPUTS:
        source = json.loads((ROOT / filename).read_text(encoding="utf-8"))
        for name, clip in source["clips"].items():
            assert name not in report["matches"]
            rows = diagnostic(clip["details"])
            report["matches"][name] = {"source": filename, "summary": summary(rows), "rows": rows}
    summaries = [x["summary"] for x in report["matches"].values() if x["summary"]["n"]]
    report["match_macro"] = {"matches": len(summaries), "median_of_match_median_along_px": median(x["median_along_px"] for x in summaries),
                             "median_fraction_lagging": median(x["fraction_lagging"] for x in summaries),
                             "matches_with_negative_median": sum(x["median_along_px"] < 0 for x in summaries)}
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, info in report["matches"].items():
        print(name, info["summary"])
    print(report["match_macro"], OUTPUT)


if __name__ == "__main__":
    main()
