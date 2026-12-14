"""Reconcile stored top-peak experiment with official aligned CSV scores."""

import csv
import json
import math
from pathlib import Path


BASE = Path("local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
TOP5 = Path("local/workspace/research_tmp/balltrack_top5_oracle.json")


def main():
    top5 = json.loads(TOP5.read_text(encoding="utf-8"))["clips"]
    official = json.loads((BASE / "five_match_author_balltrack_comparison.json").read_text(encoding="utf-8"))["clips"]
    for clip, data in top5.items():
        labels = {int(r["Frame"]): r for r in csv.DictReader((LABELS / f"{clip}_ball.csv").open(newline=""))}
        aligned = {int(r["Frame"]): r for r in csv.DictReader((BASE / f"{clip}_balltrack_aligned.csv").open(newline=""))}
        counts = {kind: 0 for kind in ("tp", "tn", "fp1", "fp2", "fn")}
        for fstr, row in data["frames"].items():
            f = int(fstr)
            gt = labels[f]
            old = aligned[f]
            assert row["official_xy"] == [int(old["X"]), int(old["Y"])]
            visible = bool(int(gt["Visibility"]))
            reported = bool(int(old["Visibility"]))
            if not visible:
                kind = "fp2" if reported else "tn"
            elif not reported:
                kind = "fn"
            else:
                xy = row["peaks"][0]["xy"]
                kind = "tp" if math.dist(xy, (float(gt["X"]), float(gt["Y"]))) < 4 else "fp1"
            counts[kind] += 1
        tp = counts["tp"]
        f1 = 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])
        print(clip, round(official[clip]["4"]["balltrack"]["f1"] * 100, 3), round(f1 * 100, 3), counts)


if __name__ == "__main__":
    main()
