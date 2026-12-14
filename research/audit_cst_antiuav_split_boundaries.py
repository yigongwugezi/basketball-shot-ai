"""Check CST release split boundaries using public sequence boxes only."""

import hashlib
import json
from collections import defaultdict
from math import hypot
from pathlib import Path


ROOT = Path(r"local/data/public_data/official_baselines/CST-Anti-UAV/annos")
OUTPUT = Path(__file__).with_name("cst_antiuav_split_boundary_audit_2026-09-23.json")


def center(row):
    x, y, w, h = map(float, row.split(","))
    return (x + w / 2, y + h / 2) if w > 0 and h > 0 else None


def main():
    groups = defaultdict(dict)
    for split in ("train", "val", "test"):
        for path in (ROOT / split).glob("*.txt"):
            name, number = path.stem.rsplit("_", 1)
            groups[name][int(number)] = (split, path)
    boundary = []
    for group, sequences in sorted(groups.items()):
        for number, (split, path) in sorted(sequences.items()):
            following = sequences.get(number + 1)
            if not following or following[0] == split:
                continue
            next_split, next_path = following
            last = path.read_text().splitlines()[-1]
            first = next_path.read_text().splitlines()[0]
            a, b = center(last), center(first)
            boundary.append({"group": group, "from": path.stem, "from_split": split,
                             "to": next_path.stem, "to_split": next_split,
                             "last_box": last, "first_box": first,
                             "endpoint_center_distance_px": round(hypot(a[0]-b[0], a[1]-b[1]), 3)
                             if a and b else None,
                             "from_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "to_sha256": hashlib.sha256(next_path.read_bytes()).hexdigest()})
    OUTPUT.write_text(json.dumps({"source": str(ROOT), "groups": {k: len(v) for k, v in groups.items()},
                                  "cross_split_consecutive_names": boundary,
                                  "limitation": "Nearby boxes support possible continuity, not proof of same raw recording."}, indent=2))
    print(json.dumps({"group_count": len(groups), "cross_split_boundaries": len(boundary),
                      "near_8px": sum(x["endpoint_center_distance_px"] is not None and
                                      x["endpoint_center_distance_px"] <= 8 for x in boundary)}))


if __name__ == "__main__":
    main()
