"""Aggregate five prespecified public RacketVision matches by five-category counts."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path("local/research/TrackNetV3_20261003/racketvision_val")
CLIPS = tuple(f"match{x}_000" for x in (144, 151, 153, 154, 173))
RESULTS = {clip: json.loads((ROOT / f"{clip}_common_scores.json").read_text()) for clip in CLIPS}
METHODS = ("tracknetv3", "wasb_03", "wasb_frame_difference")
KEYS = ("tp", "tn", "fp1", "fp2", "fn")
pooled = {}
for method in METHODS:
    counts = sum((Counter({key: RESULTS[clip]["scores"][method].get(key, 0) for key in KEYS})
                  for clip in CLIPS), Counter())
    tp = counts["tp"]
    pooled[method] = {**dict(counts), "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}
    assert sum(counts.values()) == 250
out = ROOT / "five_match_common_scores.json"
out.write_text(json.dumps({"protocol": "Five prespecified public val matches, author sparse Frame=f labels, original-image <4px; one author source, 50 labels/match, no frame independence.",
                           "clips": RESULTS, "pooled": pooled}, indent=2), encoding="utf-8")
print(out, {name: value["f1"] for name, value in pooled.items()}, flush=True)
