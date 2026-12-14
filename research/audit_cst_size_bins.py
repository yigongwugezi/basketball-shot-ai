"""Reproduce CST Anti-UAV size table and separate visible targets from absent rows."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/official_baselines/CST-Anti-UAV/annos")
OUT = Path(__file__).with_name("cst_size_bins_audit_2026-09-23.json")


def main():
    result = {"source": "https://github.com/PCwenyue/CST-Anti-UAV",
              "commit": "bd92b984ff2c5271200497243b4ee6466d7cbdbe", "splits": {}}
    for split in ("train", "val", "test"):
        boxes = [np.loadtxt(path, delimiter=",", ndmin=2) for path in sorted((ROOT / split).glob("*.txt"))]
        all_boxes = np.concatenate(boxes)
        widths = all_boxes[:, 2]
        heights = all_boxes[:, 3]
        diagonal = np.hypot(widths, heights)
        visible = (widths > 0) & (heights > 0)
        visible_tiny_returns = 0
        tiny_return_videos = 0
        for sequence in boxes:
            present = (sequence[:, 2] > 0) & (sequence[:, 3] > 0)
            indices = np.flatnonzero(present[1:] & ~present[:-1]) + 1
            first = np.flatnonzero(present)
            if len(first):
                indices = indices[indices > first[0]]
            count = int((np.hypot(sequence[indices, 2], sequence[indices, 3]) < 10).sum())
            visible_tiny_returns += count
            tiny_return_videos += count > 0
        result["splits"][split] = {"frames": len(all_boxes), "visible_tiny_lt10": int((visible & (diagonal < 10)).sum()),
                                    "absent_in_first_bin": int((~visible & (diagonal < 10)).sum()),
                                    "visible_tiny_returns_lt10": visible_tiny_returns,
                                    "videos_with_tiny_return": tiny_return_videos,
                                    "bin_counts": [int(((diagonal >= lo) & (diagonal < hi)).sum())
                                                   for lo, hi in ((0, 10), (10, 30), (30, 50), (50, np.inf))]}
    result["total"] = {key: sum(part[key] for part in result["splits"].values())
                       for key in ("frames", "visible_tiny_lt10", "absent_in_first_bin", "visible_tiny_returns_lt10", "videos_with_tiny_return")}
    result["total"]["bin_counts"] = [sum(part["bin_counts"][i] for part in result["splits"].values()) for i in range(4)]
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["total"], indent=2))


if __name__ == "__main__":
    main()
