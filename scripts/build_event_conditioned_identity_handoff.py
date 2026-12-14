"""Build the burned-evidence handoff for the next identity-chain phase."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
PHASE0 = BENCH / "P_EYE_RECOVERY_SPRINT_V1/P_EYE_RECOVERY_ATTRIBUTION_V1.json"
RECOVERY = BENCH / "P_EYE_RECOVERY_V3/GAP_AWARE_TAPNEXT_BLINK_BRIDGE_REGRESSION_V1.json"
CONTRADICTION = Path(r"local/data/experiments/EYE_EVENT_IDENTITY_V1/DIRECT_OBSERVATION_CONTRADICTION_V2/SCORES.json")
FAILURES = (5, 7, 8, 11, 13, 14, 15, 16)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output: Path) -> None:
    phase0 = {int(row["case"]): row for row in load(PHASE0)["phase0"]}
    recovery = {int(row["case"]): row for row in load(RECOVERY)["cases"]}
    contradiction = load(CONTRADICTION)
    cases = []
    for case in FAILURES:
        old, new = phase0[case], recovery[case]
        mismatch = next((row for row in old.get("candidate_score_comparisons", []) if not row["same_candidate"]), None)
        details = new.get("selection_detail") or []
        direct_matches = [row for row in details if str(row.get("status", "")).startswith("DIRECT_CANDIDATE")]
        ambiguous = [int(row["frame"]) for row in details if str(row.get("status", "")).startswith("AMBIGUOUS")]
        oov = next((int(row["frame"]) for row in details if row.get("status") == "OUT_OF_VIEW_OR_TRACKER_NOT_VISIBLE"), None)
        tracker_distances = [float(row["distance_px"]) for row in direct_matches if row.get("distance_px") is not None]
        forensic = old.get("false_trustedflight_forensics") or {}
        first_error = forensic.get("wrong_identity_start_frame")
        first_error_basis = "forensic_wrong_identity_start"
        if first_error is None and mismatch:
            first_error = int(mismatch["frame"])
            first_error_basis = "earliest_audited_x1_vs_hand_supported_mismatch_not_exact_gt_onset"
        static = old.get("static_false_target_evidence") or {}
        hand_hits = old.get("hand_supported_candidate_hits") or []
        node_pair = None
        if mismatch:
            node_pair = {
                "frame": int(mismatch["frame"]),
                "selected": mismatch["x1_winner"],
                "hand_supported_alternative": mismatch["hand_supported_alternative"],
            }
        cases.append({
            "case": case,
            "candidate_nodes": {
                "audited_competing_pair": node_pair,
                "post_anchor_direct_candidate_matches": len(direct_matches),
                "post_anchor_direct_candidate_ids": [row.get("candidate_id") for row in direct_matches],
            },
            "anchors": {
                "strong": new.get("anchor"),
                "hand_supported_run": {
                    "hits": len(hand_hits),
                    "first_frame": int(hand_hits[0]["frame"]) if hand_hits else None,
                    "last_frame": int(hand_hits[-1]["frame"]) if hand_hits else None,
                },
                "weak_or_ambiguous_frames": ambiguous,
            },
            "hand_relation": {
                "selected_at_mismatch": ((mismatch or {}).get("x1_winner") or {}).get("score_decomposition_posthoc", {}).get("hand_relation"),
                "alternative_at_mismatch": ((mismatch or {}).get("hand_supported_alternative") or {}).get("score_decomposition_posthoc", {}).get("hand_relation"),
                "original_mean_hand_distance_diameters": static.get("mean_hand_distance_diameters"),
            },
            "visibility": {
                "ambiguous_frames": ambiguous,
                "first_ambiguous_frame": min(ambiguous, default=None),
                "first_out_of_view_frame": oov,
                "tracker_only_points_are_direct": False,
            },
            "motion_or_physical_conflict": {
                "original_ball_locus_span_diameters": static.get("ball_locus_span_diameters"),
                "original_early_flight_span_diameters": static.get("early_flight_locus_span_diameters"),
                "max_tracker_candidate_distance_px": max(tracker_distances, default=None),
                "direct_contradiction_v2": "CLEAN25_07_f39_only" if case == 7 else None,
            },
            "a2_qualification": new.get("a2_gate"),
            "first_identity_error": {"frame": first_error, "basis": first_error_basis},
            "downstream_amplification_before_recovery": {
                **(old.get("downstream") or {}),
                "first_promotion": forensic.get("first_promotion"),
                "interpretation": "wrong identity reached TrustedFlight" if forensic else "identity loss led to insufficient data or wrong release; no false-TF forensic recorded",
            },
            "recovery_v3_result": {
                "identity_repaired": new.get("identity_repaired"),
                "strict_release_frame": new.get("strict_release_frame"),
                "release_within_2": new.get("release_within_2"),
                "valid_release_epoch": new.get("valid_release_epoch"),
            },
        })

    interface = {
        "node": {
            "required": ["frame", "candidate_id", "center_xy", "short_side_px", "direct", "visibility", "state", "sources", "raw_confidence", "hand_distance_diameters", "provenance"],
            "rule": "Only detector observations are direct; TAPNext/synthetic/occlusion hypotheses retain non-direct provenance.",
        },
        "edge": {
            "required": ["from_id", "to_id", "dt", "motion_residual_short_sides", "scale_residual", "hand_relation_delta", "visibility_transition", "tracker_agreement", "hard_veto_reasons"],
            "hard_vetoes": ["teleport", "visibility_terminated", "tracker_only_reacquisition", "explicit_identity_contradiction"],
        },
        "event": {
            "required": ["release_epoch", "interaction_anchor", "early_flight_window", "goal_relation"],
            "role": "Condition edge costs and admissibility; never create observations.",
        },
        "dp": {
            "state": "(frame, candidate_id_or_ambiguous, event_phase, direct_evidence_count, visibility_alive)",
            "objective": "existing detector/hand/correspondence/kinematic terms plus explicit abstention",
            "output": ["selected_path", "first_divergence", "release_epoch", "direct_evidence_frames", "a2_status", "provenance_trace"],
            "boundary": "No new numeric thresholds. Reuse frozen configs; keep A2 as final authority.",
        },
    }
    payload = {
        "schema_version": "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_HANDOFF_V1",
        "scope": "burned evidence handoff; no new experiment, fresh exam, GT edit, or production change",
        "source_hashes": {str(path): sha256(path) for path in (PHASE0, RECOVERY, CONTRADICTION)},
        "cases": cases,
        "minimal_interface": interface,
        "recommended_first_ablation": "Replay the frozen eight failures and controls through one event-conditioned DP that preserves the exact candidate pool and evidence gates; compare path divergence and downstream trust without changing A2.",
    }
    output.mkdir(parents=True, exist_ok=True)
    save(output / "EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_HANDOFF_V1.json", payload)

    lines = ["# Event-Conditioned Physical Identity Chain — handoff", "",
             "Burned evidence only. This is an interface handoff, not a new rule set or production proposal.", "",
             "| Case | Competing node | Strong anchor | Hand relation selected→alt | Visibility gaps/OOV | Motion conflict | A2 | First identity error | Downstream before recovery |", "|---:|---|---|---|---|---|---|---|---|"]
    for row in cases:
        pair = row["candidate_nodes"]["audited_competing_pair"]
        pair_text = "n/a" if not pair else f"f{pair['frame']} {pair['selected']['candidate_id']}→{pair['hand_supported_alternative']['candidate_id']}"
        anchor = row["anchors"]["strong"] or {}
        hand = row["hand_relation"]
        visibility = row["visibility"]
        motion = row["motion_or_physical_conflict"]
        downstream = row["downstream_amplification_before_recovery"]
        onset_mark = "" if row["first_identity_error"]["basis"] == "forensic_wrong_identity_start" else "*"
        lines.append(
            f"| {row['case']:02d} | {pair_text} | f{anchor.get('frame')} {anchor.get('candidate_id')} | "
            f"{hand['selected_at_mismatch']}→{hand['alternative_at_mismatch']} | "
            f"{len(visibility['ambiguous_frames'])} gaps / {visibility['first_out_of_view_frame']} | "
            f"early span {motion['original_early_flight_span_diameters']}D; max residual {motion['max_tracker_candidate_distance_px']}px | "
            f"{row['a2_qualification']['status']} | f{row['first_identity_error']['frame']}{onset_mark} | "
            f"X3 Δ{downstream.get('x3_changed_x1_frames')}, X4 Δ{downstream.get('x4_changed_x3_frames')}, TF {downstream.get('x4_tf')} |"
        )
    lines += ["", "`*` Cases without a forensic GT onset use the earliest audited X1-versus-hand-supported mismatch; this is a bound, not an exact onset.", "",
              "## Minimal graph / DP interface", "",
              "- Node: frame, candidate id/center/scale, direct flag, visibility/state, sources/confidence, hand distance, provenance.",
              "- Edge: time delta, motion/scale residual, hand transition, visibility transition, tracker agreement, hard veto reasons.",
              "- Event: ReleaseEpoch, interaction anchor, early-flight window, goal relation; events condition edges but never create observations.",
              "- DP state: `(frame, candidate-or-ambiguous, event phase, direct-evidence count, visibility-alive)`.",
              "- Output: selected path, first divergence, release epoch, direct-evidence frames, A2 status, full provenance.", "",
              "First ablation: replay the frozen eight failures plus controls with the exact existing candidate pool and frozen gates. Do not add thresholds; do not change A2; stop before fresh exam."]
    md = output / "EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_HANDOFF_V1.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(output / "EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_HANDOFF_V1_HASHES.json", {
        "json_sha256": sha256(output / "EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_HANDOFF_V1.json"),
        "md_sha256": sha256(md),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output.resolve())
