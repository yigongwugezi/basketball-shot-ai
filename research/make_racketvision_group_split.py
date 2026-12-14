"""Freeze RacketVision match-disjoint development splits without reading labels."""

import hashlib
import json
from pathlib import Path

from audit_racketvision import REVISION, SPORTS, get


OUTPUT = Path(__file__).with_name("racketvision_group_split_v1.json")


def main():
    result = {"revision": REVISION,
              "source_group": "sport+match_id proxy; original broadcast URL unavailable",
              "sports": {}}
    for sport in SPORTS:
        official = {name: [list(pair) for pair in json.loads(get(f"{sport}/info/{name}.json"))]
                    for name in ("train", "val", "test")}
        if sport == "tabletennis":
            train_matches = sorted({match for match, _ in official["train"]},
                                   key=lambda match: hashlib.sha256(
                                       f"{sport}/{match}".encode()).hexdigest())
            assert len(train_matches) == 45
            assignment = {"train": set(train_matches[:36]),
                          "val": set(train_matches[36:]),
                          "test": {match for match, _ in official["test"]}}
            clips = {name: [pair for pair in official["train"]
                            if pair[0] in assignment[name]] for name in ("train", "val")}
            clips["test"] = official["test"]
            ignored = len(official["val"])
        else:
            clips = official
            assignment = {name: {match for match, _ in pairs}
                          for name, pairs in clips.items()}
            ignored = 0
        assert all(not assignment[a] & assignment[b]
                   for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
        result["sports"][sport] = {
            "ignored_official_val_clips": ignored,
            "splits": {name: {"match_ids": sorted(assignment[name]),
                              "match_count": len(assignment[name]),
                              "clips": pairs, "clip_count": len(pairs)}
                       for name, pairs in clips.items()}}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({sport: {name: {"matches": group["match_count"],
                                    "clips": group["clip_count"]}
                              for name, group in data["splits"].items()}
                      for sport, data in result["sports"].items()}, indent=2))


if __name__ == "__main__":
    main()
