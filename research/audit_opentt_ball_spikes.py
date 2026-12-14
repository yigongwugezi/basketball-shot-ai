"""Flag isolated released ball coordinates that contradict adjacent labels."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    findings = {}
    for file in sorted((Path(args.repo) / "data" / "raw" / "ball_data").rglob("*.json")):
        points = {int(frame): (point["x"], point["y"])
                  for frame, point in json.loads(file.read_text(encoding="utf-8")).items()
                  if point["x"] >= 0 and point["y"] >= 0}
        spikes = []
        for frame, center in points.items():
            before, after = points.get(frame - 1), points.get(frame + 1)
            if before is None or after is None:
                continue
            neighbors = math.dist(before, after)
            offset = math.dist(center, ((before[0] + after[0]) / 2,
                                        (before[1] + after[1]) / 2))
            if neighbors <= 50 and offset > 200:
                spikes.append({"frame": frame, "before": before, "point": center,
                               "after": after, "neighbor_distance_px": neighbors,
                               "center_offset_px": offset})
        findings[f"{file.parent.name}/{file.stem}"] = spikes
    Path(args.output).write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    print("sources", len(findings), "spikes", sum(map(len, findings.values())),
          "by_source", {name: len(rows) for name, rows in findings.items() if rows})


if __name__ == "__main__":
    main()
