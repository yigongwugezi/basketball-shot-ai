"""Compare released VNL all.json with split-specific labels on identical clips."""

import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).parent
data = {
    name: {r["video"]: r for r in json.loads((ROOT / f"vnl_public_{name}.json").read_text(encoding="utf-8"))}
    for name in ("all", "train", "val", "test")
}


def count_matches(left, right, frame_tol, pixel_tol):
    if not left or not right:
        return 0
    adjacency = np.zeros((len(left), len(right)), dtype=np.int8)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if abs(a["frame"] - b["frame"]) > frame_tol:
                continue
            dx = (a["xy"][0] - b["xy"][0]) * 398
            dy = (a["xy"][1] - b["xy"][1]) * 224
            if pixel_tol is None or dx * dx + dy * dy <= pixel_tol * pixel_tol:
                adjacency[i, j] = 1
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(adjacency)) >= 0))


report = {"source": "https://hoangqnguyen.github.io/stes/", "archive": "vnl_1.0.zip/vnl_1.5", "files": {}}
for name in data:
    path = ROOT / f"vnl_public_{name}.json"
    rows = list(data[name].values())
    report["files"][name] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "clips": len(rows),
        "matches": len({r["video"].split("/")[0] for r in rows}),
        "frames": sum(r["num_frames"] for r in rows),
        "declared_num_events": sum(r["num_events"] for r in rows),
        "actual_events": sum(len(r["events"]) for r in rows),
        "stale_count_clips": sum(r["num_events"] != len(r["events"]) for r in rows),
        "classes": dict(collections.Counter(e["label"] for r in rows for e in r["events"])),
    }

for split in ("train", "val", "test"):
    changed = [video for video, row in data[split].items() if row != data["all"][video]]
    report["files"][split]["different_from_all_clips"] = len(changed)

comparison = {"test_match": "chn_pol_women_vnl_23_1080p", "counts": {}}
for frame_tol in (0, 1, 2, 4):
    for pixel_tol in (None, 2, 4, 6):
        per_class = {}
        for label in ("serve", "receive", "set", "spike", "block", "score"):
            matched = 0
            n_test = n_all = 0
            for video, row in data["test"].items():
                left = [e for e in row["events"] if e["label"] == label]
                right = [e for e in data["all"][video]["events"] if e["label"] == label]
                matched += count_matches(left, right, frame_tol, pixel_tol)
                n_test += len(left)
                n_all += len(right)
            per_class[label] = {"matched": matched, "test_events": n_test, "all_events": n_all}
        comparison["counts"][f"frames_{frame_tol}_px_{pixel_tol}"] = per_class
report["comparison"] = comparison
out = ROOT / "vnl_public_release_version_audit_2026-09-27.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for key in ("frames_0_px_None", "frames_1_px_None", "frames_4_px_None", "frames_0_px_6", "frames_4_px_6"):
    classes = comparison["counts"][key]
    total = sum(row["matched"] for row in classes.values())
    print(key, "matched", total, "/", sum(row["test_events"] for row in classes.values()), "test,", sum(row["all_events"] for row in classes.values()), "all")
print("saved", out)
