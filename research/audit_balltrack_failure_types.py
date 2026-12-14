"""Classify BallTrack failures against the original public human labels."""

import csv
import json
import math
from pathlib import Path


LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
PRED = Path("local/workspace/research_tmp/balltrack_top5_oracle.json")
OUT = Path("local/workspace/research_tmp/balltrack_failure_types.json")


def main():
    clips = json.loads(PRED.read_text(encoding="utf-8"))["clips"]
    report = {"protocol": "Visible human-labeled BallTrack errors at original <4px; (0,0), [4,10), [10,30), >=30; one unit per match", "clips": {}}
    for clip, data in clips.items():
        gt = {int(r["Frame"]): r for r in csv.DictReader((LABELS / f"{clip}_ball.csv").open(newline=""))}
        kinds = {"not_reported": [], "near_4_10": [], "mid_10_30": [], "far_30_plus": []}
        for fstr, row in data["frames"].items():
            f = int(fstr)
            label = gt[f]
            assert bool(int(label["Visibility"])) == row["gt_visible"]
            if not row["gt_visible"] or row["official_correct"]:
                continue
            point = row["official_xy"]
            d = math.dist(point, (float(label["X"]), float(label["Y"])))
            kind = "not_reported" if point == [0, 0] else "near_4_10" if d < 10 else "mid_10_30" if d < 30 else "far_30_plus"
            assert d >= 4
            kinds[kind].append({"frame": f, "distance_px": round(d, 3)})
        assert sum(map(len, kinds.values())) == data["visible_official_miss"]
        report["clips"][clip] = kinds
        print(clip, {k: len(v) for k, v in kinds.items()})
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
