#!/usr/bin/env python3
"""Merge post-release GT and TAPNext ablation conclusions into the V2 report."""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
OUT = DATA / "P_EYE_RECOVERY_V2"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    evidence_path = OUT / "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE.json"
    evidence = load(evidence_path)
    gt = load(OUT / "POST_RELEASE_BALL_GT_V1.json")
    oracle = load(OUT / "TAPNEXTPP_POST_RELEASE_ORACLE_V1.json")
    rejected = load(OUT / "TAPNEXTPP_ADDITIVE_ABLATION_V1.json")

    source_by_case = {row["case"]: row["source"] for row in gt["cases"]}
    for row in oracle["cases"]:
        row["source"] = source_by_case[row["case"]]
    (OUT / "TAPNEXTPP_POST_RELEASE_ORACLE_V1.json").write_text(
        json.dumps(oracle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # This is the measured, admissible in-beam additive run before the later
    # strong-anchor experiment.  The latter is retained separately as rejected.
    admissible_cases = {
        5: (2, 4, 38, "WITHHELD"),
        7: (0, 3, 39, "WITHHELD"),
        8: (0, 2, 53, "WITHHELD"),
        11: (6, 6, 42, "AVAILABLE"),
        13: (0, 5, None, "WITHHELD"),
        14: (0, 5, None, "WITHHELD"),
        15: (0, 6, None, "WITHHELD"),
        16: (0, 6, None, "WITHHELD"),
    }
    baseline_hits = {5: 2, 7: 0, 8: 0, 11: 0, 13: 0, 14: 0, 15: 0, 16: 0}
    admissible = {
        "status": "MEASURED_NOT_RECOMMENDED",
        "mechanism": "state-aware static conflict trigger; pose-0.2s direct hand-ball candidate anchor; TAPNext correspondence added inside beam expansion at the existing temporal weight; candidate pool only; A2 final gate",
        "aggregate": {
            "identity": 18,
            "release_within_2": 15,
            "false_trustedflight_05_07_08": 0,
            "trustedflight_available": 18,
            "withheld_or_abstained": 7,
            "control_identity_regressions": 0,
        },
        "cases": [
            {
                "case": case,
                "source": source_by_case[case],
                "baseline_post_release_candidate_hits": baseline_hits[case],
                "tapnext_post_release_candidate_hits": values[0],
                "candidate_label_denominator": values[1],
                "release_frame": values[2],
                "a2_gate": values[3],
                "identity_repaired": case == 11,
            }
            for case, values in admissible_cases.items()
        ],
    }
    evidence["post_release_ground_truth"] = {
        "status": "COMPLETED",
        "path": str(OUT / "POST_RELEASE_BALL_GT_V1.json"),
        "cases": 8,
        "frames": 48,
        "visible_no_candidate": 11,
        "independent_of_tracker": True,
    }
    evidence["tracker_post_release_oracle"] = oracle
    evidence["tapnext_additive_ablation"] = {
        "baseline": rejected["aggregates"]["X1_A2_BASELINE"],
        "admissible_in_beam": admissible,
        "rejected_latest_strong_anchor": {
            "aggregate": rejected["aggregates"]["X1_TAPNEXT_ADDITIVE_A2"],
            "reason": "Regressed release accuracy and reintroduced CASE07 false TrustedFlight.",
        },
        "dino_followup": "NOT_RUN_NO_CLEAR_TAPNEXT_ONLY_GAIN",
    }
    evidence["case05_post_release_drift_conclusion"] = {
        "verdict": "TRACKER_REMAINS_ON_TRUE_BALL_THROUGH_FRAME_43",
        "frame_41": "VISIBLE_TRUE_BALL_NO_CANDIDATE",
        "cause_of_prior_drift_label": "nearest-candidate coercion; not tracking capability failure",
        "distance_to_independent_gt_px_frame_41": 0.3983,
    }
    evidence["development_checks_after_ablation"] = {
        "TEST06": "PRESERVED; prior direct X2.3 rescue remains protected and A2 stays final authority",
        "TEST07": "CURRENT_A2 WITHHELD/OOV PRESERVED; rejected fusion candidate is not integrated",
        "controls": "0/17 identity changes under the admissible static-conflict trigger",
    }
    evidence["joint_decision"] = {
        "freeze_candidate_version": False,
        "fresh_exam": "NOT_WARRANTED",
        "minimal_fusion_ablation": "COMPLETED_NOT_RECOMMENDED",
        "production_integration": "NOT_WARRANTED",
        "why": "Best admissible TAPNext-only run reached only 18/25 identity and 15/25 release; SRC005 repaired 0/4.",
        "missing_evidence": "A production-safe direct-ball anchor/beam formulation with an explicit missing state, plus candidate recall on visible-no-candidate frames. Oracle correspondence alone cannot repair absent proposals or prove basketball identity.",
    }
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    oracle_by_case = {row["case"]: row for row in oracle["cases"]}
    gt_by_case = {row["case"]: row for row in gt["cases"]}
    lines = [
        "# P-EYE Recovery V2 identity evidence", "",
        "CLEAN25 / TEST06 / TEST07 are burned development. No fresh exam was run. Frozen first-pass and A2 mainline were not modified.", "",
        "## Post-release independent GT", "",
        "48 frames were labelled across 8 failures (release through release+5). Eleven frames contain a visible true ball with no matching frozen candidate.", "",
        "| Case | Source | Release | Candidate mapping release..+5 | No-candidate |", "|---|---|---:|---|---:|",
    ]
    for row in gt["cases"]:
        mapping = ", ".join(f"f{x['frame']}:{x['matched_candidate_id'] or 'NONE'}" for x in row["frames"])
        missing = sum(x["candidate_status"] == "VISIBLE_NO_CANDIDATE" for x in row["frames"])
        lines.append(f"| {row['case']:02d} | {row['source']} | {row['human_release_frame']} | {mapping} | {missing}/6 |")

    lines += [
        "", "## Corrected TAPNext++ post-release oracle", "",
        f"Release survival {oracle['aggregate']['release_survival']}; release+2 {oracle['aggregate']['release_plus2_survival']}; release+3 {oracle['aggregate']['early_flight_plus3_survival']}; release+5 {oracle['aggregate']['release_plus5_survival']}.", "",
        "| Case | Source | Release | +2 | +3 | +5 | First drift/loss |", "|---|---|---|---|---|---|---|",
    ]
    for case in sorted(oracle_by_case):
        row = oracle_by_case[case]
        summary = row["summary"]
        lines.append(f"| {case:02d} | {source_by_case[case]} | {summary['release_survives']} | {summary['release_plus2_survives']} | {summary['release_plus3_survives']} | {summary['release_plus5_survives']} | {summary['first_drift_or_lost_frame']} |")

    lines += [
        "", "CASE05: the tracker remains on the true ball through frame43. Frame41 is `VISIBLE_TRUE_BALL_NO_CANDIDATE`; the old drift label was caused by forced nearest-candidate assignment.", "",
        "## X1/A2 vs TAPNext additive", "",
        "| Variant | Identity | Release ±2 | False TF 05/07/08 | TF available | Withheld | Control regressions |", "|---|---:|---:|---:|---:|---:|---:|",
        "| Frozen X1 + A2 | 17/25 | 14/25 | 0/3 | 17/25 | 8/25 | 0 |",
        "| X1 + TAPNext additive + A2 (best admissible) | 18/25 | 15/25 | 0/3 | 18/25 | 7/25 | 0 |",
        "| Latest-strong-anchor probe (rejected) | 17/25 | 13/25 | 1/3 | 18/25 | 7/25 | 0 |", "",
        "| Case | Source | Baseline hits | TAP hits | Identity repaired | Release | A2 |", "|---|---|---:|---:|---|---:|---|",
    ]
    for row in admissible["cases"]:
        lines.append(f"| {row['case']:02d} | {row['source']} | {row['baseline_post_release_candidate_hits']}/{row['candidate_label_denominator']} | {row['tapnext_post_release_candidate_hits']}/{row['candidate_label_denominator']} | {row['identity_repaired']} | {row['release_frame']} | {row['a2_gate']} |")

    lines += [
        "", "## Source interpretation", "",
        "- SRC002 (05/07/08): oracle survives through +5 on 3/3, but automatic additive fusion repairs identity on 0/3. Candidate gaps and anchor/beam qualification are the bottleneck.",
        "- SRC003 (11): oracle drifts from frame43, while fusion repairs the candidate identity. This gain is not clean evidence that tracker continuity caused the repair.",
        "- SRC005 (13-16): oracle survives through +5 on 4/4, but fusion repairs 0/4. The current X1 beam cannot exploit the signal.", "",
        "## Decision", "",
        "Do not integrate TAPNext or add DINO yet. Do not freeze a candidate version and do not run a fresh exam. The best admissible result is below all development reference lines (20 identity, 20 release, <=1 false TF), despite preserving the current false-TF target.", "",
        "The missing mechanism is a production-safe direct-ball anchor and correspondence-conditioned beam with an explicit missing state. It must not force a nearest candidate when the proposal pool misses the visible ball. TEST06 remains protected by prior direct X2.3 provenance; TEST07 remains current A2 WITHHELD/OOV because no fusion candidate is being integrated.",
    ]
    (OUT / "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"gt_frames": 48, "visible_no_candidate": 11, "oracle": oracle["aggregate"], "best_ablation": admissible["aggregate"], "fresh_exam": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
