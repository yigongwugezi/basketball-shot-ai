"""Read-only oracle: can an existing image-motion candidate rescue BallTrack misses?"""

import csv
import json
import math
from pathlib import Path


ROOT = Path("local/research/RACKETVISION_WASB_PUBLIC_VAL_20261004")
LABELS = Path("local/data/public_data/downloads/racketvision_balltrack_val/badminton/labels")
TOP5 = Path("local/workspace/research_tmp/balltrack_top5_oracle.json")
OUT = Path("local/workspace/research_tmp/balltrack_centroid_overlap.json")
CLIPS = ("match144_000", "match151_000", "match153_000", "match154_000", "match173_000")


def close(xy, gt):
    return xy is not None and math.dist(xy, gt) < 4


def main():
    top5 = json.loads(TOP5.read_text(encoding="utf-8"))["clips"]
    report = {"protocol": "GT oracle on BallTrack visible failures only; same Frame=f; original <4px; existing fixed WASB frame-difference centroid candidate; no tuning", "clips": {}}
    for clip in CLIPS:
        labels = {int(r["Frame"]): r for r in csv.DictReader((LABELS / f"{clip}_ball.csv").open(newline=""))}
        motion = {r["t"]: r for r in json.loads((ROOT / f"motion_refinement_candidates_{clip}.json").read_text(encoding="utf-8"))}
        ball = {int(f): r for f, r in top5[clip]["frames"].items()}
        assert len(labels) == len(motion) == len(ball) == 50 and labels.keys() == motion.keys() == ball.keys()
        misses = []
        for f, label in labels.items():
            gt = [float(label["X"]), float(label["Y"])] if int(label["Visibility"]) else None
            old = motion[f]["gt_xy"]
            assert (old is None) == (gt is None), (clip, f, old, gt)
            if gt is not None:
                assert old == gt, (clip, f, old, gt)
            if gt is None or ball[f]["official_correct"]:
                continue
            candidate = motion[f]["candidate_xy"]
            hit = close(candidate, gt)
            misses.append({"frame": f, "centroid_candidate_xy": candidate, "centroid_oracle_correct": hit, "top5_oracle_correct": ball[f]["top5_oracle_correct"]})
        report["clips"][clip] = {"visible_balltrack_miss": len(misses), "centroid_rescue": sum(r["centroid_oracle_correct"] for r in misses), "top5_rescue": sum(r["top5_oracle_correct"] for r in misses), "centroid_or_top5_rescue": sum(r["centroid_oracle_correct"] or r["top5_oracle_correct"] for r in misses), "misses": misses}
        print(clip, len(misses), report["clips"][clip]["centroid_rescue"], report["clips"][clip]["centroid_or_top5_rescue"])
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
