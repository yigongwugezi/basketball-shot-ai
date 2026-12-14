"""Measure whether manual BFMD hit frames admit a three-point motion cue."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matches, by_type = [], defaultdict(Counter)
    for file in sorted((args.dir / "hit_inferred").glob("*.json")):
        hits = json.loads(file.read_text())["hits"]
        shuttle = json.loads((args.dir / "shuttle" / file.name).read_text())["predictions"][0]["result"][0]["value"]["sequence"]
        xy = {int(p["frame"]): np.array([float(p["x"])+float(p["width"])/2,
                                          float(p["y"])+float(p["height"])/2])
              for p in shuttle if p.get("enabled", True)}
        count = Counter()
        for hit in hits:
            frame, shot = int(hit["frame"]), str(hit["shot_type"])
            count["hits"] += 1
            by_type[shot]["hits"] += 1
            if frame in xy:
                count["center"] += 1
                by_type[shot]["center"] += 1
            if all(frame+offset in xy for offset in (-4, 0, 4)):
                count["triplet"] += 1
                by_type[shot]["triplet"] += 1
                before = xy[frame]-xy[frame-4]
                after = xy[frame+4]-xy[frame]
                if float(np.dot(before, after)) < 0:
                    count["turn_2d"] += 1
                    by_type[shot]["turn_2d"] += 1
                if float(before[1]*after[1]) < 0:
                    count["turn_y"] += 1
                    by_type[shot]["turn_y"] += 1
        matches.append({"match": file.stem, **count})
        print(file.stem, dict(count), flush=True)
    fields = ("hits", "center", "triplet", "turn_2d", "turn_y")
    summary = {k: sum(m.get(k, 0) for m in matches) for k in fields}
    summary["match_macro_triplet_fraction"] = float(np.mean([m.get("triplet", 0)/m["hits"] for m in matches]))
    result = {"protocol": "bfmd_hit_motion_coverage_freeze_2026-09-24.json",
              "summary": summary, "per_match": matches,
              "by_shot_type": {k: dict(v) for k, v in sorted(by_type.items())}}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
