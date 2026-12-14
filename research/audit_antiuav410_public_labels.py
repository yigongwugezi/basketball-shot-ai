"""Count author's Anti-UAV410 box/absence labels; media requires separate audit."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"local/data/public_data/Anti-UAV410_official_repo/annos")
OUT = Path(__file__).with_name("antiuav410_public_label_audit_2026-09-23.json")


def main():
    rows = []
    for split in ("train", "val", "test"):
        for path in sorted((ROOT / split).glob("*.txt")):
            raw = path.read_bytes()
            boxes = np.loadtxt(path, delimiter=",", ndmin=2)
            if boxes.shape[1] != 4 or not np.isfinite(boxes).all():
                raise ValueError(path)
            visible = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
            nonzero_absent = int(np.any(boxes[~visible] != 0, axis=1).sum())
            first = np.flatnonzero(visible)
            returns = visible[1:] & ~visible[:-1]
            if len(first):
                returns[:first[0]] = False
            return_frames = np.flatnonzero(returns) + 1
            gaps = []
            for frame in return_frames:
                gaps.append(int(frame - np.flatnonzero(visible[:frame])[-1] - 1))
            rows.append({"split": split, "sequence": path.stem,
                         "frames": len(boxes), "absent": int((~visible).sum()),
                         "nonzero_absent": nonzero_absent,
                         "visible_tiny": int(np.all(boxes[visible, 2:4] < 16, axis=1).sum()),
                         "returns": len(return_frames),
                         "tiny_returns": int(np.all(boxes[return_frames, 2:4] < 16, axis=1).sum()),
                         "return_gap_ge5": sum(g >= 5 for g in gaps),
                         "sha256": hashlib.sha256(raw).hexdigest()})
    result = {"source": "https://github.com/HwangBo94/Anti-UAV410",
              "commit": "8a8eb04d976e9386b7c9c3ada5c85e5086013d52",
              "splits": {s: {k: sum(r[k] for r in rows if r["split"] == s) for k in
                               ("frames", "absent", "nonzero_absent", "visible_tiny",
                                "returns", "tiny_returns", "return_gap_ge5")}
                         | {"sequences": sum(r["split"] == s for r in rows),
                            "sequences_with_return": sum(r["split"] == s and r["returns"] > 0 for r in rows)}
                         for s in ("train", "val", "test")},
              "per_sequence": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["splits"], indent=2))


if __name__ == "__main__":
    main()
