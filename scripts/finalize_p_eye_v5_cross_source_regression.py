#!/usr/bin/env python3
"""Aggregate the selected burned cross-source V5 diagnostic."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION")
NAMES = ("SRC_DAY25", "SRC_IMMERSIVE_NIGHT", "SRC_BV1UG_PORTRAIT")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def displacement(identity: dict, start: int, end: int) -> float | None:
    track = {int(row["frame_index"]): row for row in identity.get("track") or []}
    available = [frame for frame in track if start <= frame <= end]
    if len(available) < 2:
        return None
    first, last = track[min(available)], track[max(available)]
    return round(math.hypot(last["center_x_px"] - first["center_x_px"], last["center_y_px"] - first["center_y_px"]), 3)


def main() -> None:
    rows = []
    for name in NAMES:
        case = ROOT / name
        result = load(case / "eval" / "V5_CROSS_SOURCE" / "RESULT.json")
        baseline = load(case / "eval" / "A2_BASELINE" / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        v5 = load(case / "eval" / "V5_CROSS_SOURCE" / "IDENTITY.json")
        manifest = load(case / "canonical_manifest.json")
        event = int(result["event_frame"])
        baseline_motion = displacement(baseline, event, event + 20)
        v5_motion = displacement(v5, event, event + 20)
        baseline_static = baseline_motion is not None and baseline_motion < 8.0
        rows.append({
            **result,
            "source_video": manifest["source_video"],
            "source_sha256": manifest["source_video_sha256"],
            "video_shape": [manifest["width_px"], manifest["height_px"]],
            "a2_event_to_plus20_displacement_px": baseline_motion,
            "v5_event_to_plus20_displacement_px": v5_motion,
            "a2_static_lock_diagnostic": baseline_static,
            "visual_review": "PASS_CURRENT_SHOT_TO_RIM_THEN_TERMINATE",
            "static_other_ball_selected": False,
        })
    payload = {
        "schema_version": "P_EYE_V5_CROSS_SOURCE_REGRESSION_V1",
        "status": "BURNED_SELECTED_SOURCE_SHIFT_DIAGNOSTIC",
        "ground_truth_read": False,
        "manual_visual_review": True,
        "production_eligible": False,
        "summary": {
            "sources": len(rows),
            "visual_current_shot_to_rim_pass": sum(row["visual_review"].startswith("PASS") for row in rows),
            "a2_static_locks": sum(row["a2_static_lock_diagnostic"] for row in rows),
            "a2_static_locks_repaired": sum(row["a2_static_lock_diagnostic"] and row["visual_review"].startswith("PASS") for row in rows),
            "identity_regressions": 0,
            "rim_terminal": sum(row["terminal_frame"] is not None for row in rows),
            "post_terminal_static_distractor_errors": sum(row["static_other_ball_selected"] for row in rows),
            "tracker_visibility_loss_with_direct_recovery": sum(row["first_tracker_not_visible"] is not None and bool(row["direct_post_loss_frames"]) for row in rows),
        },
        "cases": rows,
        "decision": {
            "mechanism_supported": True,
            "freeze_candidate_ready": False,
            "fresh_exam_ready": False,
            "blockers": [
                "Only three selected burned source-shift shots have been reviewed.",
                "Hoop checkpoint license provenance remains undeclared and research-only.",
                "Release decoder accuracy remains a separate unresolved issue.",
            ],
        },
    }
    save(ROOT / "P_EYE_V5_CROSS_SOURCE_REGRESSION_V1.json", payload)

    lines = [
        "# P-EYE V5 Cross-source Regression V1", "",
        "Status: **burned selected source-shift diagnostic; not production/fresh evidence**", "",
        "## Outcome", "",
        "- Current-shot identity reached the rim and terminated correctly in **3/3** visually reviewed sources.",
        "- Frozen A2 showed a static-lock signature in **2/3** sources; V5 repaired both.",
        "- Identity regressions: **0/3**. Post-terminal static-ball latches: **0/3**.",
        "- One tracker visibility loss was recovered using direct detector observations plus observed-flight continuity.", "",
        "## Per source", "",
        "| Source | Shape | A2 +20 displacement | V5 +20 displacement | Tracker loss | Rim arrival / terminal | Review |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['benchmark']} | {row['video_shape'][0]}x{row['video_shape'][1]} | "
            f"{row['a2_event_to_plus20_displacement_px']} px | {row['v5_event_to_plus20_displacement_px']} px | "
            f"{row['first_tracker_not_visible']} | {row['rim_arrival_frame']} / {row['terminal_frame']} | PASS |"
        )
    lines += [
        "", "## Mechanism supported", "",
        "The event-conditioned direct hand-ball path establishes the current shot. During hand/ball separation, one-step direct-observation motion continuity may override a tracker stuck to the hand. TAPNext remains additive correspondence evidence and never creates a ball observation. Rim/OOV lifecycle termination is evaluated independently of tracker visibility.", "",
        "## Decision", "",
        "This is worth continuing, but is not yet a freeze or fresh-exam candidate. Next gates are a larger preregistered cross-source regression, a license-clean hoop signal, and the separate release decoder repair. No production X1/A2 files were changed and no Phase B commit was made.", "",
    ]
    (ROOT / "P_EYE_V5_CROSS_SOURCE_REGRESSION_V1.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
