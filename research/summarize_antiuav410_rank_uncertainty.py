"""Exploratory paired bootstrap over the frozen pixel-supported test groups."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent
RANKS = ROOT / "antiuav410_boundary_group_rank_2026-09-23.json"
SCORES = Path(r"local/data/public_data/Anti-UAV410_official_repo/reports/AntiUAV410/test/performance.json")
OUT = ROOT / "antiuav410_rank_uncertainty_2026-09-27.json"
PAIRS = [("AiATrack", "MixformerV2-B"), ("Super_DiMP", "Stark-ST50"),
         ("SiamRCNN", "GlobalTrack")]


def main():
    ranks = json.loads(RANKS.read_text(encoding="utf-8"))
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    names = set(next(iter(scores.values()))["seq_wise"])
    parent = {name: name for name in names}

    def root(name):
        while parent[name] != name:
            name = parent[name]
        return name

    for edge in ranks["edges"]:
        if edge["merged"]:
            parent[root(edge["after"])] = root(edge["before"])
    groups = defaultdict(list)
    for name in sorted(names):
        groups[root(name)].append(name)
    assert len(names) == 120 and len(groups) == ranks["boundary_components"] == 76
    groups = list(groups.values())
    random = np.random.default_rng(20260927)
    sample = random.integers(0, len(groups), size=(20000, len(groups)))
    output = {"protocol": "ANTIUAV410_RANK_UNCERTAINTY_FREEZE_2026-09-27.md",
              "score_sha256": hashlib.sha256(SCORES.read_bytes()).hexdigest(),
              "rank_source_sha256": hashlib.sha256(RANKS.read_bytes()).hexdigest(),
              "groups": len(groups), "bootstrap_replicates": len(sample), "pairs": []}
    assert output["score_sha256"] == ranks["score_sha256"]
    rank_rows = {row["tracker"]: row for row in ranks["trackers"]}
    for a, b in PAIRS:
        diffs = np.array([np.mean([scores[a]["seq_wise"][n]["success_score"] -
                                   scores[b]["seq_wise"][n]["success_score"] for n in group])
                          for group in groups])
        mean = float(diffs.mean())
        assert abs(mean - (rank_rows[a]["boundary_component_macro"] -
                           rank_rows[b]["boundary_component_macro"])) < 1e-12
        draws = diffs[sample].mean(axis=1)
        output["pairs"].append({"a": a, "b": b, "group_mean_difference": mean,
                                "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                                "positive_draw_fraction": float(np.mean(draws > 0))})
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
