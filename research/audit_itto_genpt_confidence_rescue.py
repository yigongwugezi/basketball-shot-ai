"""Descriptive confidence bins on already-observed public ITTO calibration events."""

import collections
import json
from pathlib import Path

HERE = Path(__file__).parent
GENPT = HERE / "itto_genpt_bestof5_dev_v1_result_2026-09-23.json"
TAPNEXT = HERE / "itto_tapnextpp_dev_baseline_v1_result_2026-09-23.json"
OUT = HERE / "itto_genpt_confidence_rescue_audit_2026-09-23.json"


def main():
    genpt = json.loads(GENPT.read_text())["events"]
    tapnext = json.loads(TAPNEXT.read_text())["events"]
    lookup = {(x["video"], x["track"], x["frame"]): x for x in tapnext}
    bounds = (0, 0.1, 0.5, 0.9, 1.01)
    buckets = collections.defaultdict(lambda: collections.Counter())
    for x in genpt:
        y = lookup[x["video"], x["track"], x["frame"]]
        value = x["genpt_confidence"]
        idx = next(i for i in range(4) if bounds[i] <= value < bounds[i+1])
        bucket = buckets[f"[{bounds[idx]},{bounds[idx+1]})|tapvisible={y['tapnextpp_visible']}"]
        bucket["n"] += 1
        bucket["genpt_correct"] += x["genpt"] <= 16
        bucket["tapnext_correct"] += y["tapnextpp"] <= 16
        bucket["genpt_unique_rescue"] += x["genpt"] <= 16 and y["tapnextpp"] > 16
        bucket["genpt_harm_if_switched"] += x["genpt"] > 16 and y["tapnextpp"] <= 16
    result = {"scope": "descriptive already-observed eight public calibration videos",
              "confidence_bins": list(bounds), "buckets": dict(sorted(buckets.items()))}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
