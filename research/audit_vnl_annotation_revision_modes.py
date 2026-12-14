"""Decompose public VNL CSV-to-JSON annotation revisions by frame/class/location."""

import collections
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).parent
STAGES = (
    ("same_frame_class_px05", 0, True, 0.5),
    ("same_frame_class_px6", 0, True, 6),
    ("same_frame_class_any_xy", 0, True, None),
    ("frame4_class_px6", 4, True, 6),
    ("frame4_class_any_xy", 4, True, None),
    ("frame4_any_class_px6", 4, False, 6),
    ("frame4_any_class_any_xy", 4, False, None),
)


def compatible(a, b, frame_tol, require_class, pixel_tol):
    if abs(a["frame"] - b["frame"]) > frame_tol:
        return False
    if require_class and a["label"] != b["label"]:
        return False
    if pixel_tol is None:
        return True
    return np.linalg.norm((np.array(a["xy"]) - np.array(b["xy"])) * 224) <= pixel_tol


report = {"stages": [stage[0] for stage in STAGES], "splits": {}}
for split in ("train", "val", "test"):
    csv_rows = json.loads((ROOT / f"vnl_public_csv_{split}.json").read_text(encoding="utf-8"))
    json_rows = {
        r["video"]: r
        for r in json.loads((ROOT / f"vnl_public_{split}.json").read_text(encoding="utf-8"))
    }
    clips = []
    for source in csv_rows:
        published = json_rows[source["video"]]
        left, right = source["events"], published["events"]
        remaining_left, remaining_right = set(range(len(left))), set(range(len(right)))
        counts = {}
        class_switches = collections.Counter()
        for name, frame_tol, require_class, pixel_tol in STAGES:
            li, ri = sorted(remaining_left), sorted(remaining_right)
            matrix = np.zeros((len(li), len(ri)), dtype=np.int8)
            for i, a in enumerate(li):
                for j, b in enumerate(ri):
                    if compatible(left[a], right[b], frame_tol, require_class, pixel_tol):
                        matrix[i, j] = 1
            pairs = []
            if matrix.size and matrix.any():
                matching = maximum_bipartite_matching(csr_matrix(matrix), perm_type="column")
                pairs = [(li[i], ri[j]) for i, j in enumerate(matching) if j >= 0]
            counts[name] = len(pairs)
            for a, b in pairs:
                remaining_left.remove(a)
                remaining_right.remove(b)
                if left[a]["label"] != right[b]["label"]:
                    class_switches[f"{left[a]['label']}->{right[b]['label']}"] += 1
        clips.append({
            "video": source["video"],
            "match": source["video"].split("/")[0],
            "csv_events": len(left),
            "json_events": len(right),
            "matched_by_stage": counts,
            "unmatched_csv": len(remaining_left),
            "unmatched_json": len(remaining_right),
            "unmatched_csv_classes": dict(collections.Counter(left[i]["label"] for i in remaining_left)),
            "unmatched_json_classes": dict(collections.Counter(right[i]["label"] for i in remaining_right)),
            "class_switches": dict(class_switches),
        })
    summary = {
        "clips": len(clips),
        "csv_events": sum(c["csv_events"] for c in clips),
        "json_events": sum(c["json_events"] for c in clips),
        "matched_by_stage": {
            name: sum(c["matched_by_stage"][name] for c in clips)
            for name, *_ in STAGES
        },
        "unmatched_csv": sum(c["unmatched_csv"] for c in clips),
        "unmatched_json": sum(c["unmatched_json"] for c in clips),
        "unmatched_csv_classes": dict(sum((collections.Counter(c["unmatched_csv_classes"]) for c in clips), collections.Counter())),
        "unmatched_json_classes": dict(sum((collections.Counter(c["unmatched_json_classes"]) for c in clips), collections.Counter())),
        "class_switches": dict(sum((collections.Counter(c["class_switches"]) for c in clips), collections.Counter())),
    }
    report["splits"][split] = {"summary": summary, "clips": clips}
    print(split, summary, flush=True)

out = ROOT / "vnl_public_annotation_revision_modes_2026-09-27.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved", out)
