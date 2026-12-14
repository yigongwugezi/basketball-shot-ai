"""Read-only GT oracle audit of published BlurBall on BallTrack test misses."""

import json
import math
from pathlib import Path


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
NAMES = ("match1_000", "match10_000", "match11_000", "match12_000", "match13_000")


def main():
    ball = json.loads((ROOT / "balltrack_dark_official_test.json").read_text(encoding="utf-8"))["clips"]
    report = {}
    for name in NAMES:
        blur = json.loads((ROOT / f"{name}_blurball_eval.json").read_text(encoding="utf-8"))
        assert blur["source"] == "BlurBall checkpoint eval step=3 / threshold=0.5 / blob score=sum"
        predictions = blur["predictions"]
        details = []
        for row in ball[name]["details"]:
            fid = row["frame"]
            assert fid < len(predictions) and predictions[fid]["frame"] == fid
            other = predictions[fid]
            dist = math.dist((other["x"], other["y"]), row["gt"][1:]) if other["visible"] and row["gt"][0] else None
            details.append({"frame": fid, "gt_visible": bool(row["gt"][0]),
                            "balltrack_missing": row["official"] is None,
                            "blurball_visible": other["visible"], "blurball_dist": dist,
                            "blurball_correct_4px": dist is not None and dist < 4})
        fn = [row for row in details if row["gt_visible"] and row["balltrack_missing"]]
        report[name] = {"balltrack_fn": len(fn),
                        "blurball_no_point": sum(not row["blurball_visible"] for row in fn),
                        "blurball_hit_lt4": sum(row["blurball_dist"] is not None and row["blurball_dist"] < 4 for row in fn),
                        "blurball_near_4to12": sum(row["blurball_dist"] is not None and 4 <= row["blurball_dist"] < 12 for row in fn),
                        "blurball_far_ge12": sum(row["blurball_dist"] is not None and row["blurball_dist"] >= 12 for row in fn),
                        "details": fn, "published_blurball_f1": blur["strict_4px"]["f1"]}
        assert sum(report[name][k] for k in ("blurball_no_point", "blurball_hit_lt4", "blurball_near_4to12", "blurball_far_ge12")) == len(fn)
    output = ROOT / "balltrack_blurball_test_fn_oracle.json"
    output.write_text(json.dumps({"protocol": "Posthoc GT-only candidate existence on already opened public official test; not a deployable selector", "clips": report}, indent=2), encoding="utf-8")
    print({key: sum(row[key] for row in report.values()) for key in ("balltrack_fn", "blurball_no_point", "blurball_hit_lt4", "blurball_near_4to12", "blurball_far_ge12")})
    print(output)


if __name__ == "__main__":
    main()
