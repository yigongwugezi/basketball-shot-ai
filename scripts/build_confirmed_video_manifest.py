"""Build the human-reviewed video manifest used by product validation.

The manifest keeps two different questions separate:
1. Is the clip a real shot?
2. Is its visual evidence reliable enough to validate a product subsystem?
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "artifacts" / "batch29_sequential_product_validation_20260922.json"
OUTPUT = ROOT / "artifacts" / "confirmed_video_ground_truth_20260923.json"

STATUS_BY_SEQUENCE = {
    **{sequence: "CONFIRMED_NON_SHOT" for sequence in range(1, 7)},
    7: "CONFIRMED_SHOT",
    8: "CONFIRMED_SHOT",
    9: "CONFIRMED_NON_SHOT",
    10: "CONFIRMED_SHOT",
    11: "CONFIRMED_SHOT",
    12: "CONFIRMED_SHOT",
    13: "CONFIRMED_SHOT",
    **{sequence: "EXCLUDED_UNRESOLVABLE" for sequence in range(14, 19)},
    19: "CONFIRMED_SHOT",
    20: "CONFIRMED_SHOT",
    21: "CONFIRMED_SHOT",
    22: "CONFIRMED_SHOT",
    37: "CONFIRMED_SHOT",
}

# These clips have both a confirmed shot and a manually checked action event.
ACTION_EVENT_VALIDATION = {7, 8, 10, 11, 12, 19, 20, 21, 22, 37}

# Technique rules for stationary jump shots must not use moving attempts as if
# they were negatives or positives for stationary-shot thresholds.
STATIONARY_TECHNIQUE_VALIDATION = {7, 8, 10, 11, 12}
MOVING_CONTEXT_VALIDATION = {19, 20, 21, 22}
VIEW_CONTEXT_VALIDATION = {37}

# These clips also have a manually checked continuous free-flight interval.
BALL_FLIGHT_VALIDATION = {7, 8, 10, 11, 12, 19, 21, 22}

DIAGNOSTIC_EXPECTATIONS = {
    7: {"primary_code": "early_ball_set", "start_frame": 14, "end_frame": 44},
    8: {"primary_code": "early_ball_set", "start_frame": 14, "end_frame": 44},
    10: {"primary_code": "early_ball_set", "start_frame": 16, "end_frame": 46},
    11: {"primary_code": "early_ball_set", "start_frame": 15, "end_frame": 45},
    12: {"primary_code": "early_ball_set", "start_frame": 12, "end_frame": 42},
    19: {"primary_code": "moving_shot_context", "start_frame": 29, "end_frame": 35},
    20: {"primary_code": "moving_shot_context", "start_frame": 35, "end_frame": 50},
    21: {"primary_code": "moving_shot_context", "start_frame": 30, "end_frame": 45},
    22: {"primary_code": "moving_shot_context", "start_frame": 29, "end_frame": 44},
    37: {"primary_code": "rear_view_context", "start_frame": 20, "end_frame": 28},
}


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    audit_by_sequence = {case["sequence"]: case for case in audit["cases"]}
    video_folder = Path(audit["video_folder"])
    rows = []

    for video_path in sorted(video_folder.glob("*.mp4")):
        sequence = int(video_path.name.split("_", 1)[0])
        case = audit_by_sequence.get(sequence, {})
        status = STATUS_BY_SEQUENCE.get(sequence, "UNREVIEWED")
        notes = case.get("human_ground_truth")
        source = "batch29_manual_original_frame_review" if case else None

        if sequence == 13:
            notes = "完整投篮；树木背景下篮球身份不可可靠辨认，不用于动作或球路规则验证。"
            source = "user_confirmation_and_original_frame_review"
        elif sequence == 37:
            notes = "背对镜头的完整投篮；球可见，但当前 2D 骨架视角不适合验证动作诊断。"
            source = "user_confirmation"

        rows.append(
            {
                "sequence": sequence,
                "file": video_path.name,
                "path": str(video_path),
                "shot_label": status,
                "action_event_validation_eligible": sequence in ACTION_EVENT_VALIDATION,
                "stationary_technique_validation_eligible": sequence in STATIONARY_TECHNIQUE_VALIDATION,
                "moving_context_validation_eligible": sequence in MOVING_CONTEXT_VALIDATION,
                "view_context_validation_eligible": sequence in VIEW_CONTEXT_VALIDATION,
                "ball_flight_validation_eligible": sequence in BALL_FLIGHT_VALIDATION,
                "diagnostic_expectation": DIAGNOSTIC_EXPECTATIONS.get(sequence),
                "source": source,
                "notes": notes,
            }
        )

    payload = {
        "version": "2026-09-23.1",
        "policy": {
            "shot_label": "Only human-confirmed clips receive a shot/non-shot label.",
            "action_validation": "Requires a confirmed shot and a manually checked release/action event.",
            "ball_flight_validation": "Requires a confirmed shot and a manually checked continuous basketball identity interval.",
            "unreviewed": "Must not be used as a positive or negative validation example.",
        },
        "summary": {
            "total": len(rows),
            "confirmed_shots": sum(row["shot_label"] == "CONFIRMED_SHOT" for row in rows),
            "confirmed_non_shots": sum(row["shot_label"] == "CONFIRMED_NON_SHOT" for row in rows),
            "excluded_unresolvable": sum(row["shot_label"] == "EXCLUDED_UNRESOLVABLE" for row in rows),
            "unreviewed": sum(row["shot_label"] == "UNREVIEWED" for row in rows),
            "action_event_validation_eligible": sum(row["action_event_validation_eligible"] for row in rows),
            "stationary_technique_validation_eligible": sum(row["stationary_technique_validation_eligible"] for row in rows),
            "moving_context_validation_eligible": sum(row["moving_context_validation_eligible"] for row in rows),
            "view_context_validation_eligible": sum(row["view_context_validation_eligible"] for row in rows),
            "ball_flight_validation_eligible": sum(row["ball_flight_validation_eligible"] for row in rows),
        },
        "videos": rows,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
