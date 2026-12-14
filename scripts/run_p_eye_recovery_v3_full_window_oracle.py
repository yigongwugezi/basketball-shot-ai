#!/usr/bin/env python3
"""Isolate pre-release identity evidence from the frozen release decoder."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from statistics import median

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import build_candidates, frozen_release_for_identity
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v3_ceiling_oracles import synthetic_gt_item

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
V2 = DATA / "P_EYE_RECOVERY_V2"
V3 = DATA / "P_EYE_RECOVERY_V3"

# Manually reviewed from raw RGB plus candidate-only sheets. TAPNext output was
# excluded. These are the only new labels in this discriminator.
PRE_RELEASE_LABELS = {
    7: [(35, "f35:c0", "HIGH"), (36, "f36:c0", "HIGH"),
        (37, "f37:c0", "HIGH"), (38, "f38:c1", "MEDIUM")],
    8: [(37, "f37:c0", "HIGH"), (38, "f38:c0", "HIGH"),
        (39, "f39:c0", "HIGH"), (40, "f40:c0", "HIGH")],
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def full_pool(x1: dict):
    return build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))


def freeze_pre_release_gt() -> dict[int, dict]:
    releases = {
        index + 1: row["human_release_reference_frame"]
        for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])
    }
    cases = []
    overlay_dir = V3 / "pre_release_gt_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for case, labels in PRE_RELEASE_LABELS.items():
        directory = FIRST / f"CASE_{case:02d}"
        x1 = load(directory / "FIRST_PASS_X1.json")
        by_id = {candidate.observation_id: candidate for candidates in full_pool(x1).values() for candidate in candidates}
        frames, tiles = [], []
        for frame, candidate_id, confidence in labels:
            candidate = by_id[candidate_id]
            frames.append({
                "frame": frame,
                "release_offset": frame - int(releases[case]),
                "visibility": "VISIBLE",
                "center_xy": [round(candidate.center_x, 4), round(candidate.center_y, 4)],
                "candidate_status": "MATCHED_CANDIDATE",
                "matched_candidate_id": candidate_id,
                "annotation_confidence": confidence,
                "annotation_basis": "manual_raw_rgb_and_candidate_only_sheet",
            })
            image = cv2.imread(str(directory / "frames" / f"frame_{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(frame)
            cv2.circle(image, (round(candidate.center_x), round(candidate.center_y)), 14, (0, 255, 0), 3)
            cv2.putText(image, f"GT {candidate_id}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        .8, (0, 255, 0), 2, cv2.LINE_AA)
            tiles.append(image)
        cv2.imwrite(str(overlay_dir / f"CASE_{case:02d}_release_minus4_to_minus1.jpg"),
                    cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])]))
        cases.append({"case": case, "source": "SRC002", "human_release_frame": releases[case], "frames": frames})

    payload = {
        "schema_version": "P_EYE_RECOVERY_V3_PRE_RELEASE_BALL_GT_V1",
        "scope": "Burned CLEAN25 CASE07/08 only; human release-4 through release-1.",
        "independence": "Annotated from raw RGB and candidate-only sheets; no TAPNext output was shown.",
        "cases": cases,
    }
    (V3 / "PRE_RELEASE_BALL_GT_V1.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# P-EYE Recovery V3 pre-release ball GT V1", "",
        "Burned CLEAN25 CASE07/08 only. Raw RGB and candidate-only sheets; TAPNext excluded.", "",
        "| Case | Human release | Frame | Offset | Candidate | Confidence |", "|---|---:|---:|---:|---|---|",
    ]
    for item in cases:
        for row in item["frames"]:
            lines.append(f"| {item['case']:02d} | {item['human_release_frame']} | {row['frame']} | {row['release_offset']} | {row['matched_candidate_id']} | {row['annotation_confidence']} |")
    (V3 / "PRE_RELEASE_BALL_GT_V1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {row["case"]: row for row in cases}


def oracle_identity(x1: dict, pre: dict, post: dict) -> dict:
    by_id = {candidate.observation_id: candidate for candidates in full_pool(x1).values() for candidate in candidates}
    matched_ids = [row["matched_candidate_id"] for row in [*pre["frames"], *post["frames"]] if row.get("matched_candidate_id")]
    oracle_short_side = float(median(by_id[candidate_id].short_side for candidate_id in matched_ids))
    fps = float((x1.get("summary") or {}).get("fps") or 30.0)
    chosen = {}
    provenance = []
    for row in pre["frames"]:
        candidate = by_id[row["matched_candidate_id"]]
        chosen[row["frame"]] = synthetic_gt_item(
            row["frame"], row["center_xy"], row["frame"] / fps,
            float(candidate.short_side or oracle_short_side), "independent_pre_release_gt",
        )
        provenance.append({"frame": row["frame"], "status": "INDEPENDENT_PRE_RELEASE_GT_CANDIDATE", "candidate_id": candidate.observation_id})
    for row in post["frames"]:
        frame = int(row["frame"])
        candidate_id = row.get("matched_candidate_id")
        short_side = float(by_id[candidate_id].short_side or oracle_short_side) if candidate_id else oracle_short_side
        chosen[frame] = synthetic_gt_item(
            frame, row["center_xy"], frame / fps, short_side, "independent_post_release_gt"
        )
        provenance.append({
            "frame": frame,
            "status": "INDEPENDENT_POST_RELEASE_GT_CANDIDATE" if candidate_id else "INDEPENDENT_POST_RELEASE_GT_NODE",
            "candidate_id": candidate_id,
        })
    identity = copy.deepcopy(x1)
    identity["track"] = [chosen[frame] for frame in sorted(chosen)]
    identity["recovery_v3_oracle"] = {"type": "O_FULL_WINDOW", "production_eligible": False, "provenance": provenance}
    return identity


def main() -> None:
    V3.mkdir(parents=True, exist_ok=True)
    pre = freeze_pre_release_gt()
    post = {row["case"]: row for row in load(V2 / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    prior = load(V3 / "P_EYE_RECOVERY_V3_CEILING_ORACLES_V2.json")
    prior_recall = {row["case"]: row for row in prior["cases"]["O_RECALL"]}
    rows = []
    for case in sorted(PRE_RELEASE_LABELS):
        directory = FIRST / f"CASE_{case:02d}"
        identity = oracle_identity(load(directory / "FIRST_PASS_X1.json"), pre[case], post[case])
        release, attempt = frozen_release_for_identity(identity, load(directory / "FIRST_PASS_X2_X2_2.json"))
        strict = (release.get("summary") or {}).get("strict_release_frame")
        human = int(pre[case]["human_release_frame"])
        rows.append({
            "case": case,
            "source": "SRC002",
            "human_release_frame": human,
            "strict_release_frame": strict,
            "release_error_frames": None if strict is None else int(strict) - human,
            "release_within_2": strict is not None and abs(int(strict) - human) <= 2,
            "valid_release_epoch": bool(attempt.get("valid_epoch")),
            "last_contact_frame": attempt.get("last_contact"),
            "ball_rise_frame": attempt.get("ball_rise"),
            "contact_coverage": attempt.get("contact_coverage"),
            "a2_gate": tf_gate(identity, release),
            "release_window_states": [
                state for state in (release.get("human_ball_release") or {}).get("contact_state_sequence", [])
                if human - 4 <= int(state["frame"]) <= human + 5
            ],
        })

    prior_total = int(prior["aggregates"]["O_RECALL"]["release_within_2"].split("/")[0])
    previous_successes = sum(prior_recall[case]["release_within_2"] for case in PRE_RELEASE_LABELS)
    full_successes = sum(row["release_within_2"] for row in rows)
    total_release = prior_total - previous_successes + full_successes
    if full_successes == 0:
        bottleneck = "FROZEN_RELEASE_DECODER"
    elif previous_successes == full_successes:
        bottleneck = "POST_RELEASE_PROPOSAL_RECALL_WITH_DECODER_CAPABILITY_CONFIRMED"
    else:
        bottleneck = "MIXED_PRE_RELEASE_EVIDENCE_AND_DECODER"
    decision = {
        "isolated_bottleneck": bottleneck,
        "diagnostic_release_within_2": f"{total_release}/25",
        "production_candidate_frozen": False,
        "fresh_exam": False,
        "next_action": (
            "Build one burned-set ablation that uses trusted direct-ball anchors plus correspondence to bridge proposal gaps without promoting tracker-only evidence to direct basketball evidence; keep A2 final authority."
            if bottleneck == "POST_RELEASE_PROPOSAL_RECALL_WITH_DECODER_CAPABILITY_CONFIRMED"
            else "Inspect the frozen contact-to-separation decoder on the cases that still fail; do not weaken thresholds."
        ),
    }
    payload = {
        "schema_version": "P_EYE_RECOVERY_V3_FULL_WINDOW_ORACLE_V2",
        "supersedes": "V1, which inherited the invalid ORACLE_GT_NODE-to-MISSING adapter mapping.",
        "scope": "Burned CLEAN25 CASE07/08 diagnostic only; frozen release decoder and A2 unchanged.",
        "cases": rows,
        "decision": decision,
    }
    (V3 / "O_FULL_WINDOW_ORACLE_V2.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# P-EYE Recovery V3 O_FULL_WINDOW oracle", "",
        "V2 correction: every independently labelled GT frame enters as direct oracle-only evidence. V1 is invalid for capability conclusions because its GT nodes mapped to MISSING.", "",
        "Independent true-ball identity covers human release-4 through release+5. Frozen release decoder and A2 are unchanged.", "",
        "| Case | Human release | Strict release | Error | Release ±2 | Last contact | A2 |", "|---|---:|---:|---:|---|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row['case']:02d} | {row['human_release_frame']} | {row['strict_release_frame']} | {row['release_error_frames']} | {row['release_within_2']} | {row['last_contact_frame']} | {row['a2_gate']['status']} |")
    lines += [
        "", "## Decision", "",
        f"Isolated bottleneck: `{bottleneck}`.", "",
        f"Diagnostic CLEAN25 Release ±2 ceiling: `{total_release}/25`.", "",
        decision["next_action"],
    ]
    (V3 / "O_FULL_WINDOW_ORACLE_V2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cases": rows, "decision": decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
