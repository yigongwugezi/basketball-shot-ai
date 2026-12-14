"""Qualify RGBDT500's released test labels for genuinely tiny targets."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/RGBDT500_Evaluation_Toolkit")
OUT = Path(__file__).with_name("rgbdt500_public_test_label_audit_2026-09-23.json")


def main():
    names = (ROOT / "sequence_evaluation_config" / "testing_set.txt").read_text().splitlines()
    rows = []
    for name in names:
        path = ROOT / "annos" / f"{name}.txt"
        absent_path = ROOT / "annos" / "absent" / f"{name}.txt"
        boxes = np.loadtxt(path, delimiter=",", ndmin=2)
        absent = np.atleast_1d(np.loadtxt(absent_path, ndmin=1)).astype(bool)
        assert len(boxes) == len(absent) and boxes.shape[1] == 4
        present = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        tiny = present & (boxes[:, 2] < 16) & (boxes[:, 3] < 16)
        returns = np.flatnonzero(present[1:] & ~present[:-1]) + 1
        first = np.flatnonzero(present)
        if len(first):
            returns = returns[returns > first[0]]
        rows.append({"sequence": name, "frames": len(boxes), "visible": int(present.sum()),
                     "tiny_both_lt16": int(tiny.sum()), "absent_flags": int(absent.sum()),
                     "absent_box_mismatches": int((absent != ~present).sum()),
                     "returns": len(returns), "tiny_returns": int(tiny[returns].sum()),
                     "boxes_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "absent_sha256": hashlib.sha256(absent_path.read_bytes()).hexdigest()})
    result = {"source": "https://github.com/xuefeng-zhu5/RGBDT500_Evaluation_Toolkit",
              "commit": "2e837e2a417a1deb848eee7cca40bf53f4b94fe4",
              "scope": "Official evaluation toolkit test annotations only; dataset media not downloaded or paired.",
              "totals": {key: sum(row[key] for row in rows)
                         for key in ("frames", "visible", "tiny_both_lt16", "absent_flags",
                                     "absent_box_mismatches", "returns", "tiny_returns")}
              | {"test_videos": len(rows), "videos_with_tiny": sum(row["tiny_both_lt16"] > 0 for row in rows),
                 "videos_with_returns": sum(row["returns"] > 0 for row in rows)},
              "per_video": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["totals"], indent=2))


if __name__ == "__main__":
    main()
