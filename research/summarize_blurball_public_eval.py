"""Summarize frozen BlurBall public-data probes by video and source."""

import hashlib
import json
from pathlib import Path


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
GROUPS = {
    "blurball_game22_midpoint": [ROOT / f"game22_{i:03d}_midpoint_eval_step3.json" for i in range(1, 11)],
    "racketvision_tabletennis": [
        ROOT / f"racketvision_{name}_eval_step3.json"
        for name in ("match6_000", "match22_001", "match34_000", "match39_000", "match49_000")
    ],
}


def scores(rows, threshold):
    tp = sum(row["distance"] is not None and row["distance"] < threshold for row in rows)
    fp = sum(row["pred_visible"] and (
        not row["gt_visible"] or row["distance"] >= threshold
    ) for row in rows)
    fn = sum(row["gt_visible"] and not row["pred_visible"] for row in rows)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn)}


def main():
    summary = {}
    for group, paths in GROUPS.items():
        items = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        rows = [row for item in items for row in item["rows"]]
        summary[group] = {
            "videos": len(paths), "labeled_frames": len(rows),
            "raw_frames": sum(item["frames"] for item in items),
            "evaluated_frames": sum(len(item["predictions"]) for item in items),
            "thresholds": {str(t): scores(rows, t) for t in (4, 8, 12)},
            "clips": [
                {"video": Path(item["video"]).name,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest().upper(),
                 "strict_4px": item["strict_4px"]}
                for path, item in zip(paths, items)
            ],
        }
    target = ROOT / "blurball_public_eval_summary.json"
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({group: {k: v for k, v in values.items() if k != "clips"}
                      for group, values in summary.items()}, indent=2))
    print(target)


if __name__ == "__main__":
    main()
