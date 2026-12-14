"""Count released CST Anti-UAV box and absence labels by independent sequence."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/official_baselines/CST-Anti-UAV")
OUT = Path(__file__).with_name("cst_antiuav_public_label_audit_2026-09-23.json")


def main():
    rows = []
    for split in ("train", "val", "test"):
        for path in sorted((ROOT / "annos" / split).glob("*.txt")):
            raw = path.read_bytes()
            boxes = np.loadtxt(path, delimiter=",", ndmin=2)
            assert boxes.shape[1] == 4 and np.isfinite(boxes).all()
            visible = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
            assert np.all(boxes[~visible] == 0)
            returns = visible[1:] & ~visible[:-1]
            after_query = np.flatnonzero(visible)
            if len(after_query):
                returns[: after_query[0]] = False
            return_frames = np.flatnonzero(returns) + 1
            gaps = []
            for frame in return_frames:
                prior = np.flatnonzero(visible[:frame])
                gaps.append(int(frame - prior[-1] - 1))
            sizes = boxes[visible, 2:4]
            rows.append(
                {
                    "split": split,
                    "sequence": path.stem,
                    "frames": int(len(boxes)),
                    "visible_frames": int(visible.sum()),
                    "zero_box_frames": int((~visible).sum()),
                    "strict_return_events": int(returns.sum()),
                    "return_gap_lengths": gaps,
                    "return_box_both_dimensions_under_16": int(
                        np.all(boxes[return_frames, 2:4] < 16, axis=1).sum()
                    ),
                    "first_visible_frame": int(after_query[0]) if len(after_query) else None,
                    "visible_boxes_both_dimensions_under_16": int(
                        np.all(sizes < 16, axis=1).sum()
                    ),
                    "visible_boxes_area_under_256": int(
                        (np.prod(sizes, axis=1) < 256).sum()
                    ),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
    result = {
        "source": "https://github.com/PCwenyue/CST-Anti-UAV",
        "commit": "bd92b984ff2c5271200497243b4ee6466d7cbdbe",
        "total_sequences": len(rows),
        "total_frames": sum(r["frames"] for r in rows),
        "total_zero_box_frames": sum(r["zero_box_frames"] for r in rows),
        "total_strict_return_events": sum(r["strict_return_events"] for r in rows),
        "return_gaps_at_least_5": sum(
            sum(g >= 5 for g in r["return_gap_lengths"]) for r in rows
        ),
        "return_gaps_at_least_10": sum(
            sum(g >= 10 for g in r["return_gap_lengths"]) for r in rows
        ),
        "return_gaps_at_least_30": sum(
            sum(g >= 30 for g in r["return_gap_lengths"]) for r in rows
        ),
        "return_boxes_both_dimensions_under_16": sum(
            r["return_box_both_dimensions_under_16"] for r in rows
        ),
        "sequences_with_return": sum(r["strict_return_events"] > 0 for r in rows),
        "visible_boxes_both_dimensions_under_16": sum(
            r["visible_boxes_both_dimensions_under_16"] for r in rows
        ),
        "visible_boxes_area_under_256": sum(
            r["visible_boxes_area_under_256"] for r in rows
        ),
        "per_split": {
            split: {
                "sequences": sum(r["split"] == split for r in rows),
                "frames": sum(r["frames"] for r in rows if r["split"] == split),
                "zero_box_frames": sum(
                    r["zero_box_frames"] for r in rows if r["split"] == split
                ),
                "strict_return_events": sum(
                    r["strict_return_events"] for r in rows if r["split"] == split
                ),
                "sequences_with_return": sum(
                    r["split"] == split and r["strict_return_events"] > 0
                    for r in rows
                ),
            }
            for split in ("train", "val", "test")
        },
        "per_sequence": rows,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_sequence"}, indent=2))


if __name__ == "__main__":
    main()
