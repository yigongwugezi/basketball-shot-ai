"""Reproduce Anti-UAV410 size table and distinguish absent from visible boxes."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/Anti-UAV410_official_repo/annos")
OUT = Path(__file__).with_name("antiuav410_size_bins_audit_2026-09-23.json")


def main():
    result = {"source": "https://github.com/HwangBo94/Anti-UAV410",
              "commit": "8a8eb04d976e9386b7c9c3ada5c85e5086013d52",
              "size_metric": "hypot(width,height); bins [0,10), [10,30), [30,50), [50,infinity)",
              "splits": {}}
    all_boxes = []
    for split in ("train", "val", "test"):
        arrays = [np.loadtxt(path, delimiter=",", ndmin=2) for path in sorted((ROOT / split).glob("*.txt"))]
        boxes = np.concatenate(arrays)
        all_boxes.append(boxes)
        visible = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        diagonal = np.hypot(boxes[:, 2], boxes[:, 3])
        tiny_returns = 0
        tiny_return_videos = 0
        for sequence in arrays:
            present = (sequence[:, 2] > 0) & (sequence[:, 3] > 0)
            indices = np.flatnonzero(present[1:] & ~present[:-1]) + 1
            first = np.flatnonzero(present)
            if len(first):
                indices = indices[indices > first[0]]
            count = int((np.hypot(sequence[indices, 2], sequence[indices, 3]) < 10).sum())
            tiny_returns += count
            tiny_return_videos += count > 0
        result["splits"][split] = {"frames": len(boxes), "visible_tiny_lt10": int((visible & (diagonal < 10)).sum()),
                                    "absent_in_first_bin": int((~visible & (diagonal < 10)).sum()),
                                    "visible_tiny_returns_lt10": tiny_returns,
                                    "videos_with_tiny_return": tiny_return_videos,
                                    "bin_counts": [int(((diagonal >= lo) & (diagonal < hi)).sum())
                                                   for lo, hi in ((0, 10), (10, 30), (30, 50), (50, np.inf))]}
    boxes = np.concatenate(all_boxes)
    visible = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
    diagonal = np.hypot(boxes[:, 2], boxes[:, 3])
    result["total"] = {"frames": len(boxes), "visible_tiny_lt10": int((visible & (diagonal < 10)).sum()),
                       "absent_in_first_bin": int((~visible & (diagonal < 10)).sum()),
                       "visible_tiny_returns_lt10": sum(part["visible_tiny_returns_lt10"] for part in result["splits"].values()),
                       "videos_with_tiny_return": sum(part["videos_with_tiny_return"] for part in result["splits"].values()),
                       "bin_counts": [int(((diagonal >= lo) & (diagonal < hi)).sum())
                                      for lo, hi in ((0, 10), (10, 30), (30, 50), (50, np.inf))]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["total"], indent=2))


if __name__ == "__main__":
    main()
