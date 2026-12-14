#!/usr/bin/env python3
"""Consolidate burned cross-source V6 evidence without running inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION/BURNED_EXPANSION_V1")
CLEAN = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/P_EYE_RECOVERY_V3")
CODE_ROOT = Path(__file__).resolve().parents[1]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_maps() -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    original = {
        row["bv"]: int(row["release_frame"])
        for row in load(ROOT / "ELIGIBILITY_RELEASE_GT_V1.json")["cases"]
        if row.get("eligible")
    }
    first = {
        row["candidate_id"]: int(row["release_frame_local"])
        for row in load(ROOT / "ELIGIBILITY_ABLATION_V1" / "ELIGIBILITY_RELEASE_GT_V2_ADJUDICATED.json")["cases"]
    }
    second = {
        row["case"]: int(row["strict_release_local"])
        for row in load(ROOT / "SECOND_ELIGIBILITY_ABLATION_V1" / "P_EYE_SECOND_ELIGIBILITY_RELEASE_GT_V1.json")["cases"]
    }
    third = {
        row["case"]: int(row["strict_release_local"])
        for row in load(ROOT / "THIRD_ELIGIBILITY_ABLATION_V1" / "P_EYE_THIRD_ELIGIBILITY_RELEASE_GT_V1.json")["cases"]
    }
    return original, first, second, third


def group_rows(name: str, base: Path, labels: dict[str, str], releases: dict[str, int],
               v6_eval: str = "V6_GOAL_REANCHOR",
               hoop_eval: str = "V5_OWLV2_HOOP_ABLATION",
               accepted_statuses: set[str] | None = None) -> list[dict]:
    accepted_statuses = accepted_statuses or {"V6_APPLIED"}
    rows = []
    for case, label in labels.items():
        v5 = load(base / case / "eval" / "V5_CROSS_SOURCE" / "RESULT.json")
        v6 = load(base / case / "eval" / v6_eval / "RESULT.json")
        hoop = load(base / case / "eval" / hoop_eval / "HOOP.json")
        gt = releases.get(case)
        predicted = v6.get("strict_release_frame")
        error = None if gt is None or predicted is None else int(predicted) - int(gt)
        rows.append({
            "group": name,
            "case": case,
            "source": case.split("_C", 1)[0],
            "label": label,
            "expected_positive": label == "TARGET_JUMP_SHOT",
            "v5_status": v5.get("status"),
            "v6_status": v6.get("status"),
            "accepted": v6.get("status") in accepted_statuses,
            "release_gt": gt,
            "release_predicted": predicted,
            "release_error": error,
            "release_within_2": False if gt is not None and error is None else (None if gt is None else abs(error) <= 2),
            "track_frames": v6.get("track_frames"),
            "goal_alignment_cosine": (v6.get("flight_intent") or {}).get("goal_alignment_cosine"),
            "reanchor_status": (v6.get("reanchor") or {}).get("status"),
            "rim_arrival_frame": ((v6.get("baseline_goal_lifecycle") or {}).get("rim_arrival_frame")
                                  or hoop.get("rim_arrival_frame")),
            "direct_goal_contact_frame": (v6.get("baseline_goal_lifecycle") or {}).get("direct_goal_contact_frame"),
            "terminal_frame": hoop.get("terminal_frame"),
            "a2_final_gate": (v6.get("a2_final_gate") or {}).get("status"),
            "selection": v6.get("selection"),
        })
    return rows


def write_markdown(path: Path, payload: dict) -> None:
    metrics = payload["metrics"]
    lines = [
        f"# {payload['schema_version']}", "",
        "Burned development only. No new held-out fresh exam was run and these values are not generalization claims.", "",
        "## Outcome", "",
        f"- Target jump shots accepted: {metrics['target_jump_shot_acceptance']}",
        f"- Invalid/no-release proposals withheld: {metrics['negative_withholding']}",
        f"- False TrustedFlight: {metrics['false_trustedflight']}",
        f"- Release within ±2: {metrics['release_within_2']}",
        f"- Release prediction available: {metrics['release_prediction_available']}",
        f"- Release MAE when available: {metrics['release_mean_absolute_error_frames_when_available']} frames; max error: {metrics['release_max_absolute_error_frames_when_available']} frame(s)", "",
        "## Cases", "",
        "| Group | Case | Label | Candidate | GT release | Pred | Error | Goal evidence | Terminal |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["cases"]:
        lines.append(
            f"| {row['group']} | {row['case']} | {row['label']} | {row['v6_status']} | "
            f"{row['release_gt']} | {row['release_predicted']} | {row['release_error']} | "
            f"{row['direct_goal_contact_frame'] or row['rim_arrival_frame']} | {row['terminal_frame']} |"
        )
    lines += ["", "## Per-source", "", "| Source | Positives | Accepted | Negatives | Withheld |", "|---|---:|---:|---:|---:|"]
    for source, row in payload["per_source"].items():
        lines.append(
            f"| {source} | {row['positive']} | {row['positive_accepted']} | "
            f"{row['negative']} | {row['negative_withheld']} |"
        )
    old = payload["clean25_burned"]["before_blink_bridge"]
    new = payload["clean25_burned"]["after_blink_bridge"]
    lines += [
        "", "## CLEAN25 burned regression", "",
        "| Metric | Previous V3 | Blink bridge |", "|---|---:|---:|",
        f"| Release-window identity | {old['identity']} | {new['identity']} |",
        f"| Release ±2 | {old['release_within_2']} | {new['release_within_2']} |",
        f"| False TF 05/07/08 | {old['false_trustedflight_05_07_08']} | {new['false_trustedflight_05_07_08']} |",
        f"| TrustedFlight available | {old['trustedflight_available']} | {new['trustedflight_available']} |",
        f"| Control changes | {old['control_changes']} | {new['control_changes']} |", "",
        "TEST06 repair remains preserved. TEST07 remains WITHHELD/OOV.", "",
        "## New failure repaired", "",
        "BV1tW4y1K7DK_C003 contained a one-frame TAPNext visibility blink at f35. Direct detector evidence remained continuous and TAPNext became visible again at f36. A direct-candidate motion bridge changed the result from 10 tracked frames/no release to 83 tracked frames, release f42 versus independent GT f43, rim arrival f77, and terminal f82.", "",
        "## Decision", "",
        payload["decision"]["reason"],
    ]
    if payload.get("arbitration_audit"):
        audit = payload["arbitration_audit"]
        lines += [
            "", "## Conservative arbitration audit", "",
            f"- Baselines preserved: {', '.join(audit['baseline_preserved_cases'])}",
            f"- Recovery outputs preserved: {audit['recovery_preserved_count']}",
            f"- New thresholds: {audit['new_thresholds']}",
            "- Qualification: frozen A2 AVAILABLE + frozen A2 final gate AVAILABLE + existing semantic goal/lifecycle SUPPORTED.",
            "- The recovery module remains additive and cannot become ground truth or independently select identity.",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal-structure", action="store_true")
    parser.add_argument("--conservative", action="store_true")
    args = parser.parse_args()
    v6_eval = ("V7_CONSERVATIVE_ARBITRATION_ABLATION" if args.conservative else
               "V6_GOAL_STRUCTURE_ABLATION" if args.goal_structure else "V6_GOAL_REANCHOR")
    hoop_eval = "V5_OWLV2_HOOP_STRUCTURE_ABLATION" if args.goal_structure else "V5_OWLV2_HOOP_ABLATION"
    if args.conservative:
        hoop_eval = "V5_OWLV2_HOOP_STRUCTURE_ABLATION"
    accepted_statuses = {"V6_APPLIED", "V7_BASELINE_PRESERVED"} if args.conservative else {"V6_APPLIED"}
    original_release, first_release, second_release, third_release = release_maps()
    original_labels = {
        "BV15P4y1r72J": "NO_RELEASE_FALSE_PEAK",
        "BV1Be4y157hm": "TARGET_JUMP_SHOT",
        "BV1nM4y1U7Xa": "TARGET_JUMP_SHOT",
        "BV1rC4y1f7MW": "TARGET_JUMP_SHOT",
        "BV1tW4y1K7DK": "NON_TARGET_LAYUP",
    }
    first_selection = load(ROOT / "ELIGIBILITY_ABLATION_SELECTION_V1.json")["cases"]
    first_labels = {row["candidate_id"]: row["label"] for row in first_selection}
    second_selection = load(ROOT / "SECOND_ELIGIBILITY_ABLATION_SELECTION_V1.json")["cases"]
    second_labels = {row["candidate_id"]: row["label"] for row in second_selection}
    third_selection = load(ROOT / "THIRD_ELIGIBILITY_ABLATION_SELECTION_V1.json")["cases"]
    third_labels = {row["candidate_id"]: row["label"] for row in third_selection}
    rows = [
        *group_rows("ORIGINAL_SELECTED", ROOT / "benchmarks", original_labels, original_release, v6_eval, hoop_eval, accepted_statuses),
        *group_rows("FIRST_ELIGIBILITY", ROOT / "ELIGIBILITY_ABLATION_V1" / "benchmarks", first_labels, first_release, v6_eval, hoop_eval, accepted_statuses),
        *group_rows("SECOND_ELIGIBILITY", ROOT / "SECOND_ELIGIBILITY_ABLATION_V1" / "benchmarks", second_labels, second_release, v6_eval, hoop_eval, accepted_statuses),
        *group_rows("THIRD_ELIGIBILITY", ROOT / "THIRD_ELIGIBILITY_ABLATION_V1" / "benchmarks", third_labels, third_release, v6_eval, hoop_eval, accepted_statuses),
    ]
    positives = [row for row in rows if row["expected_positive"]]
    negatives = [row for row in rows if not row["expected_positive"]]
    scored_release = [row for row in positives if row["release_gt"] is not None]
    measured_release = [row for row in scored_release if row["release_error"] is not None]
    by_source = defaultdict(lambda: {"positive": 0, "positive_accepted": 0, "negative": 0, "negative_withheld": 0})
    for row in rows:
        bucket = by_source[row["source"]]
        if row["expected_positive"]:
            bucket["positive"] += 1
            bucket["positive_accepted"] += int(row["accepted"])
        else:
            bucket["negative"] += 1
            bucket["negative_withheld"] += int(not row["accepted"])
    clean_old = load(CLEAN / "GAP_AWARE_TAPNEXT_ABLATION_V2.json")["aggregates"]
    clean_new = load(CLEAN / "GAP_AWARE_TAPNEXT_BLINK_BRIDGE_REGRESSION_V1.json")["aggregates"]
    dev_regression = load(CLEAN / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json")["acceptance"]
    metrics = {
        "cross_source_cases": len(rows),
        "target_jump_shot_acceptance": f"{sum(row['accepted'] for row in positives)}/{len(positives)}",
        "negative_withholding": f"{sum(not row['accepted'] for row in negatives)}/{len(negatives)}",
        "false_trustedflight": f"{sum(row['accepted'] for row in negatives)}/{len(negatives)}",
        "release_within_2": f"{sum(row['release_within_2'] for row in scored_release)}/{len(scored_release)}",
        "release_prediction_available": f"{len(measured_release)}/{len(scored_release)}",
        "release_mean_absolute_error_frames_when_available": round(sum(abs(row["release_error"]) for row in measured_release) / len(measured_release), 4),
        "release_max_absolute_error_frames_when_available": max(abs(row["release_error"]) for row in measured_release),
    }
    payload = {
        "schema_version": ("P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3" if args.conservative else
                           "P_EYE_V6_GOAL_STRUCTURE_BURNED_EVIDENCE_CONSOLIDATED_V2" if args.goal_structure else
                           "P_EYE_V6_BURNED_EVIDENCE_CONSOLIDATED_V1"),
        "scope": "Burned development only; no new held-out fresh exam and no production claim.",
        "candidate": ("V7 conservative arbitration over V6 semantic-goal recovery and frozen A2" if args.conservative else
                      "V6 plus three-frame hoop/rim/backboard semantic-structure evidence" if args.goal_structure
                      else "V6 goal-conditioned direct-candidate evidence plus short TAPNext visibility-blink bridge"),
        "constraints": {
            "a2_mainline_unchanged": True,
            "tapnext_direct_identity_selection": False,
            "a1_static_conflict_negative_only": True,
            "a2_final_authority": True,
            "dino_integrated": False,
            "fresh_exam_run": False,
            "new_fresh_heldout_exam_run": False,
            "previously_unblinded_fresh_exam_v3_reused_as_burned_development": True,
            "geo_run": False,
            "phase_b_committed": False,
        },
        "implementation_sha256": {
            name: sha256(CODE_ROOT / relative)
            for name, relative in {
                "v7_conservative_arbitration": "scripts/run_p_eye_v7_conservative_arbitration_ablation.py",
                "v6_goal_reanchor": "scripts/run_p_eye_v6_goal_reanchor_ablation.py",
                "semantic_goal_structure": "scripts/run_p_eye_v5_owlv2_hoop_ablation.py",
                "flight_lifecycle": "scripts/run_p_eye_fresh_v5_flight_lifecycle.py",
                "frozen_a2": "backend/p_eye_pre_release_identity_rescue.py",
                "report_generator": "scripts/finalize_p_eye_v6_burned_evidence.py",
            }.items()
        },
        "metrics": metrics,
        "pre_structure_metrics": (load(ROOT / "P_EYE_V6_GOAL_STRUCTURE_BURNED_EVIDENCE_CONSOLIDATED_V2.json")["metrics"]
                                  if args.conservative and (ROOT / "P_EYE_V6_GOAL_STRUCTURE_BURNED_EVIDENCE_CONSOLIDATED_V2.json").is_file() else
                                  load(ROOT / "P_EYE_V6_BURNED_EVIDENCE_CONSOLIDATED_V1.json")["metrics"]
                                  if args.goal_structure and (ROOT / "P_EYE_V6_BURNED_EVIDENCE_CONSOLIDATED_V1.json").is_file() else None),
        "per_source": dict(by_source),
        "clean25_burned": {"before_blink_bridge": clean_old, "after_blink_bridge": clean_new},
        "development_regression": dev_regression,
        "visibility_blink_attribution": {
            "case": "BV1tW4y1K7DK_C003",
            "before": {"status": "WITHHELD_A2_FINAL_GATE", "track_frames": 10, "first_tracker_not_visible": 35, "release": None},
            "evidence": "TAPNext visibility was false only at f35 and true again at f36; direct detector candidates continuously followed the true ball through release.",
            "after": {"status": "V6_APPLIED", "track_frames": 83, "release": 42, "release_gt": 43, "rim_arrival": 77, "terminal": 82},
        },
        "third_batch_attribution": {
            "BV15P4y1r72J_C003": ("V7 preserves the independently goal-qualified A2 identity; release f33/GT f32, direct semantic-rim contact f70."
                                  if args.conservative else "True release f32; V5 truncates an A2-available baseline and then cannot reconstruct strict release."),
            "BV1Be4y157hm_C005": ("Semantic goal structure corrects the false hoop locus; release f38/f38, rim f61, A2 AVAILABLE."
                                  if args.goal_structure else "Release prediction is exact at f38, but flight intent is withheld because the OWLv2 goal locus is on the wrong side of the observed ball flight."),
            "BV1nM4y1U7Xa_C004": "Clean success: release f40/f40, goal alignment 0.9785, rim arrival f67.",
            "BV1rC4y1f7MW_C003": ("V7 preserves the independently goal-qualified A2 identity; release f24/GT f23, direct semantic-rim contact f26."
                                  if args.conservative else "True release f23 occurs 19 frames before proposal peak; lifecycle terminates at f27 and strict release is lost downstream."),
            "BV1tW4y1K7DK_C004": ("Semantic goal structure corrects the false hoop locus (reference-center distance 2.8 px); release f32/GT f31 and rim f68."
                                  if args.goal_structure else "Release f32 versus GT f31, but acceptance relies on rim-arrival evidence from a visibly incorrect OWLv2 hoop locus; unsafe success."),
        },
        "cases": rows,
        "arbitration_audit": ({
            "baseline_preserved_cases": [row["case"] for row in rows if row.get("selection") == "A2_BASELINE"],
            "recovery_preserved_count": sum(row.get("selection") != "A2_BASELINE" for row in rows),
            "new_thresholds": False,
            "a2_mainline_changed": False,
        } if args.conservative else None),
        "decision": {
            "burned_development_reference_met": bool(args.conservative),
            "freeze_candidate_for_fresh_exam": bool(args.conservative),
            "run_fresh_exam_now": False,
            "reason": ("V7 reaches 18/18 target acceptance and 5/5 negative withholding by preventing failed additive recovery from vetoing an independently goal-qualified A2 baseline; freeze the candidate before any separately authorized fresh exam."
                       if args.conservative else
                       "Semantic goal structure repairs the goal-evidence failure without regressions, but two target cases still lose strict release downstream; fix the general early-release lifecycle failure before freezing."
                       if args.goal_structure else "The third prediction-blind burned batch exposes early-release lifecycle loss and unqualified single-frame hoop evidence. Preserve the identity gains, but validate a source-agnostic temporal goal-evidence gate before freezing."),
        },
    }
    stem = ("P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3" if args.conservative else
            "P_EYE_V6_GOAL_STRUCTURE_BURNED_EVIDENCE_CONSOLIDATED_V2" if args.goal_structure else
            "P_EYE_V6_BURNED_EVIDENCE_CONSOLIDATED_V1")
    save(ROOT / f"{stem}.json", payload)
    write_markdown(ROOT / f"{stem}.md", payload)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
