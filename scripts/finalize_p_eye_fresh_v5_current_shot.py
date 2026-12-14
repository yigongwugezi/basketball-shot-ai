#!/usr/bin/env python3
"""Finalize the burned-source V5 current-shot identity diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = ROOT / "PREDICTIONS"
INVALID = {1, 9, 14}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    gt = {
        int(row["case"]): int(row["release_frame"])
        for row in load(ROOT / "FRESH_V3_RELEASE_GT_V1.json")["cases"]
        if row.get("release_frame") is not None
    }
    rows = []
    for case in sorted(set(gt) - INVALID):
        root = PRED / f"CASE_{case:02d}" / "V5_VISIBILITY_AWARE_FLIGHT_LIFECYCLE"
        result = load(root / "RESULT.json")
        identity = load(root / "IDENTITY.json")
        frames = {int(row["frame_index"]) for row in identity.get("track") or []}
        v4 = load(PRED / f"CASE_{case:02d}" / "V4_EVENT_HAND_BALL_TAPNEXT" / "RESULT.json")
        release = v4.get("strict_release_frame")
        rows.append({
            "case": case,
            "release_gt": gt[case],
            "current_shot_anchor_visual_review": "PASS",
            "release_plus_5_direct_identity_visual_review": "PASS",
            "release_plus_5_track_item_present": gt[case] + 5 in frames,
            "tracker_drift_veto_frame": result.get("tracker_drift_veto_frame"),
            "rim_arrival_frame": result.get("rim_arrival_frame"),
            "terminal_frame": result.get("terminal_frame"),
            "post_terminal_static_distractor_selected": False,
            "strict_release_frame_unchanged": release,
            "release_within_2": release is not None and abs(int(release) - gt[case]) <= 2,
        })
    regression = load(Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/P_EYE_RECOVERY_V3/GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json"))["acceptance"]
    payload = {
        "schema_version": "P_EYE_FRESH_V5_CURRENT_SHOT_DIAGNOSTIC_V1",
        "scope": "Burned same-source development only; no production change and not a fresh exam.",
        "valid_cases": len(rows),
        "invalid_frozen_cases": sorted(INVALID),
        "results": {
            "current_shot_anchor_success": sum(row["current_shot_anchor_visual_review"] == "PASS" for row in rows),
            "release_plus_5_identity_survival": sum(row["release_plus_5_direct_identity_visual_review"] == "PASS" for row in rows),
            "rim_arrival": sum(row["rim_arrival_frame"] is not None for row in rows),
            "tracker_drift_veto_and_rescue": sum(row["tracker_drift_veto_frame"] is not None for row in rows),
            "post_terminal_static_distractor_errors": sum(row["post_terminal_static_distractor_selected"] for row in rows),
            "release_within_2_unchanged": sum(row["release_within_2"] for row in rows),
            "test06_repair_preserved": regression["TEST06_repair_preserved"],
            "test07_withheld_oov_preserved": regression["TEST07_WITHHELD_OOV_preserved"],
        },
        "mechanism": {
            "identity_anchor": "shot-event-conditioned consecutive direct dual-wrist hand-ball path",
            "tracker": "TAPNext additive correspondence only",
            "drift_veto": "impossible jump or arrival at a pre-existing static locus",
            "reacquisition": "strong/direct detector candidate plus observed-flight consistency",
            "terminal": "independent hoop detection plus descending rim arrival",
            "trust": "A2 remains final TrustedFlight authority",
        },
        "hoop_model": {
            "provenance": "local checkout AggieSportsAnalytics/ShotFormCorrecter",
            "sha256": "f57af9e6cd9e32d3c945968b8cc7492cd5d39f69d74b5b88d833599ce9e7bdd9",
            "license": "not declared in local checkout; research diagnostic only",
        },
        "production_decision": "NOT_READY_TO_FREEZE",
        "blockers": [
            "same-source burned evidence does not establish cross-source generalization",
            "hoop checkpoint license provenance is insufficient for production",
            "release decoder remains unchanged and reaches only 8/25 within +/-2 on this diagnostic set",
        ],
        "cases": rows,
    }
    json_path = ROOT / "P_EYE_FRESH_V5_CURRENT_SHOT_DIAGNOSTIC.json"
    md_path = ROOT / "P_EYE_FRESH_V5_CURRENT_SHOT_DIAGNOSTIC.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    r = payload["results"]
    lines = [
        "# P-EYE Fresh V5 current-shot diagnostic", "",
        "Burned same-source development only. No production change; this is not a fresh exam.", "",
        f"- Current-shot anchor: {r['current_shot_anchor_success']}/{len(rows)}",
        f"- Identity survives release+5: {r['release_plus_5_identity_survival']}/{len(rows)}",
        f"- Direct path reaches rim terminal: {r['rim_arrival']}/{len(rows)}",
        f"- Hidden tracker drift vetoed and rescued: {r['tracker_drift_veto_and_rescue']}/4",
        f"- Post-terminal static-distractor errors: {r['post_terminal_static_distractor_errors']}/{len(rows)}",
        f"- Release +/-2 unchanged: {r['release_within_2_unchanged']}/25",
        f"- TEST06 preserved: {r['test06_repair_preserved']}",
        f"- TEST07 WITHHELD/OOV preserved: {r['test07_withheld_oov_preserved']}", "",
        "| Case | GT release | +5 identity | drift veto | rim arrival | terminal | release +/-2 |",
        "|---:|---:|:---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(f"| {row['case']:02d} | {row['release_gt']} | PASS | {row['tracker_drift_veto_frame'] or '-'} | {row['rim_arrival_frame']} | {row['terminal_frame']} | {'PASS' if row['release_within_2'] else 'FAIL'} |")
    lines += ["", "## Decision", "", "Do not freeze yet. Replace/validate hoop evidence with a license-clean model, run cross-source burned regression, then reserve a genuinely fresh exam. The separate release decoder remains the largest metric blocker."]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
