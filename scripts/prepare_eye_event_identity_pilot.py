#!/usr/bin/env python3
"""Inventory existing burned evidence; never derive manual ball GT from predictions."""
import argparse
import hashlib
import json
from pathlib import Path

BENCH = Path(r"local/data/benchmarks/P-EYE-01")
CLEAN = BENCH / "CLEAN25_V0"
EXPANSION = BENCH / "V5_CROSS_SOURCE_REGRESSION" / "BURNED_EXPANSION_V1"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    gt_path = CLEAN / "P_EYE_RECOVERY_V2" / "POST_RELEASE_BALL_GT_V1.json"
    old_path = CLEAN / "P_EYE_RECOVERY_V3" / "GAP_AWARE_TAPNEXT_BLINK_BRIDGE_REGRESSION_V1.json"
    gt = load(gt_path)
    previous = {r["case"]: r for r in load(old_path)["cases"]}
    coverage_rows = []
    for case in gt["cases"]:
        prediction = previous[case["case"]]
        selections = {int(r["frame"]): r for r in prediction.get("selection_detail", [])}
        labels = [r for r in case["frames"] if r["visibility"] == "VISIBLE"]
        matched = [r for r in labels if r.get("matched_candidate_id")]
        hits = sum(selections.get(r["frame"], {}).get("candidate_id") == r["matched_candidate_id"] for r in matched)
        coverage_rows.append({"case": case["case"], "visible_labeled_frames": len(labels),
                              "frames_with_labeled_candidate": len(matched), "correct_selected_candidate_frames": hits,
                              "visible_frames_without_labeled_candidate": [r["frame"] for r in labels if not r.get("matched_candidate_id")],
                              "candidate_identity_accuracy": hits / len(matched) if matched else None,
                              "confirmed_candidate_coverage_over_all_visible": hits / len(labels) if labels else None,
                              "all_visible_frames_have_correct_confirmed_candidate": hits == len(labels),
                              "note": "Unmatched visible frames stay in coverage denominator. Tracker-only geometry is not a confirmed observation."})
    audit = {"scope": "re-scoring saved burned evidence, NOT a new inference or full-clip identity test",
             "gt_path": str(gt_path), "gt_sha256": hashlib.sha256(gt_path.read_bytes()).hexdigest(),
             "prediction_path": str(old_path), "cases": coverage_rows,
             "totals": {key: sum(row[key] for row in coverage_rows) for key in
                        ("visible_labeled_frames", "frames_with_labeled_candidate", "correct_selected_candidate_frames")}}
    (args.output / "VISIBLE_COVERAGE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    evidence = load(EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json")
    allowed = {r["case"]: r for r in evidence["cases"]}
    available = {}
    for path in EXPANSION.rglob("V7_CONSERVATIVE_ARBITRATION_ABLATION/RESULT.json"):
        case_dir = path.parents[2]
        if case_dir.name in allowed:
            if case_dir.name in available:
                raise ValueError(f"Duplicate case: {case_dir.name}")
            available[case_dir.name] = case_dir
    assert set(available) == set(allowed)
    cases = []
    for key in sorted(allowed):
        entry, directory = allowed[key], available[key]
        manifest = load(directory / "canonical_manifest.json")
        release = entry["release_gt"]
        # Windows depend only on existing event GT, never V7 terminal/prediction.
        start = max(0, release - 8) if release is not None else 0
        end = min(manifest["frame_count"] - 1, release + 45) if release is not None else manifest["frame_count"] - 1
        rows = [{"frame": frame, "visibility": "UNLABELED", "ball_xy": None,
                 "phase": "UNLABELED", "identity_id": None, "annotation_basis": None}
                for frame in range(start, end + 1)]
        template = {"case": key, "source_group": entry["source"], "burned": True,
                    "event_label": entry["label"], "existing_human_release_gt": release,
                    "source_video": manifest["source_video"], "frames_dir": str(directory / "frames"),
                    "frame_count": manifest["frame_count"], "fps": manifest["fps"],
                    "frame_coordinate_system": "zero-based original decoded frame pixels",
                    "annotation_status": "PENDING_RAW_RGB_REVIEW", "frames": rows}
        (args.output / f"{key}_GT_TEMPLATE.json").write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
        cases.append({"case": key, "source_group": entry["source"], "label": entry["label"],
                      "requested_frames": len(rows), "window": [start, end], "annotation_status": "PENDING"})
    inventory = {"status": "ANNOTATION_QUEUE_PREPARED_NOT_LABELED", "cases": cases,
                 "source_groups": sorted({row["source_group"] for row in cases}),
                 "new_video_downloads": 0, "new_fresh_exam": False,
                 "split_rule": "Group by parent source video; never split neighboring frames/clips into train and validation",
                 "evaluation_rule": "Score all visible labeled frames, explicit missing/OOV, identity switches, release and boundary windows",
                 "forbidden": "No detector/tracker outputs copied into manual GT; no inferred hidden coordinates scored as visible GT"}
    (args.output / "PILOT_INVENTORY.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"coverage": audit["totals"], "pilot_cases": len(cases),
                      "sources": len(inventory["source_groups"]), "pending_frames": sum(r["requested_frames"] for r in cases)}))


if __name__ == "__main__":
    main()
