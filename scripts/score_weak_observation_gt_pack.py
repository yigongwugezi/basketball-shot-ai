"""Validate and score the sealed weak-observation audit after human review."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ablate_wasb_identity_gaps import load, save, sha256


def validate(gt, draft):
    if len(gt) != len(draft) or [row.get("annotation_id") for row in gt] != [row.get("annotation_id") for row in draft]:
        raise ValueError("GT rows do not exactly match the sealed 25-frame draft")
    for row in gt:
        if row.get("review_status") != "VERIFIED":
            raise ValueError(f"Incomplete review: {row.get('annotation_id')}")
        visible = row.get("ball_visible")
        box, center = row.get("gt_bbox_xyxy"), row.get("gt_center_xy")
        if visible is True and (not box or not center or row.get("gt_apparent_diameter_px") is None):
            raise ValueError(f"Visible row lacks a ball box: {row.get('annotation_id')}")
        if visible is not True and (box is not None or center is not None):
            raise ValueError(f"Non-visible/ambiguous row retains a box: {row.get('annotation_id')}")
        if row.get("temporally_inferred_present") is True and visible is not None:
            raise ValueError(f"Temporally inferred present must be AMBIGUOUS: {row.get('annotation_id')}")


def main(pack, gt_path):
    manifest = load(pack / "MANIFEST.json")
    draft, gt = load(pack / "gt_draft.json"), load(gt_path)
    validate(gt, draft)
    sealed_path = pack / "SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json"
    if sha256(sealed_path) != manifest["sealed_predictions_sha256"]:
        raise ValueError("Sealed predictions changed after pack creation")
    predictions = {row["annotation_id"]: row["selected_observation"] for row in load(sealed_path)}
    details, distances = [], []
    by_source = {}
    for row in gt:
        prediction = predictions[row["annotation_id"]]
        distance = None
        distance_diameters = None
        if row["ball_visible"] is True:
            distance = math.dist([prediction["center_x_px"], prediction["center_y_px"]], row["gt_center_xy"])
            distance_diameters = distance / max(float(row["gt_apparent_diameter_px"]), 1.)
            distances.append(distance)
        result = {"annotation_id": row["annotation_id"], "case": row["case"], "source_group": row["source_group"],
                  "frame": row["frame_index"], "visibility": row["ball_visible"], "occluded": row.get("occluded"),
                  "temporally_inferred_present": row.get("temporally_inferred_present"),
                  "near_hand": row.get("near_hand"), "free_flight": row.get("free_flight"), "near_rim": row.get("near_rim"),
                  "prediction_xy": [prediction["center_x_px"], prediction["center_y_px"]],
                  "gt_xy": row.get("gt_center_xy"), "distance_px": distance,
                  "distance_gt_diameters": distance_diameters, "within_8px": distance is not None and distance <= 8,
                  "within_16px": distance is not None and distance <= 16, "within_one_gt_diameter": distance_diameters is not None and distance_diameters <= 1}
        details.append(result)
        source = by_source.setdefault(row["source_group"], {"frames": 0, "visible": 0, "within_16px": 0})
        source["frames"] += 1; source["visible"] += row["ball_visible"] is True; source["within_16px"] += result["within_16px"]
    summary = {"frames": len(gt), "visible": sum(row["ball_visible"] is True for row in gt),
               "not_visible": sum(row["ball_visible"] is False for row in gt),
               "ambiguous": sum(row["ball_visible"] is None for row in gt),
               "temporally_inferred_present": sum(row.get("temporally_inferred_present") is True for row in gt),
               "visible_within_8px": sum(row["within_8px"] for row in details),
               "visible_within_16px": sum(row["within_16px"] for row in details),
               "visible_within_one_gt_diameter": sum(row["within_one_gt_diameter"] for row in details),
               "median_distance_px": statistics.median(distances) if distances else None,
               "maximum_distance_px": max(distances, default=None), "by_source": by_source}
    payload = {"schema_version": "P_EYE_WEAK_OBSERVATION_GT_SCORE_V1", "scope": "burned development",
               "selection_bias": "Model-informed low-confidence run sampling; coordinates were hidden during annotation. Not fresh held-out.",
               "thresholds": "8/16 px and one GT diameter reported together; no post-label threshold selection",
               "summary": summary, "frames": details}
    shutil.copy2(gt_path, pack / "VERIFIED_GT.json")
    save(pack / "SCORE.json", payload)
    lines = ["# Weak-observation GT score", "", payload["selection_bias"], "",
             f"Visible / not visible / ambiguous: {summary['visible']} / {summary['not_visible']} / {summary['ambiguous']}",
             f"Temporally inferred present but not visually localizable: {summary['temporally_inferred_present']}",
             f"Selected point within 8 px: {summary['visible_within_8px']}/{summary['visible']}",
             f"Selected point within 16 px: {summary['visible_within_16px']}/{summary['visible']}",
             f"Selected point within one GT diameter: {summary['visible_within_one_gt_diameter']}/{summary['visible']}",
             f"Median / maximum error: {summary['median_distance_px']} / {summary['maximum_distance_px']} px", "",
             "No training, production promotion or fresh-exam claim follows automatically from this audit."]
    (pack / "SCORE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    args = parser.parse_args()
    main(args.pack, args.gt)
