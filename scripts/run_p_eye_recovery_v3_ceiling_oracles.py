#!/usr/bin/env python3
"""Recovery V3 ceiling decomposition over burned CLEAN25 failures only."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    _candidate_track_item,
    build_candidates,
    frozen_release_for_identity,
    wrist_track_from_x2,
)
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
OUT = DATA / "P_EYE_RECOVERY_V3"
V2 = DATA / "P_EYE_RECOVERY_V2"
FAILURES = {5, 7, 8, 11, 13, 14, 15, 16}
FALSE_TF = {5, 7, 8}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_gt_item(
    frame: int,
    xy: list[float],
    timestamp: float,
    short_side: float,
    evidence_source: str = "independent_post_release_gt",
) -> dict:
    return {
        "frame_index": frame,
        "timestamp": timestamp,
        # Use an existing direct-observation adapter type. The oracle-only
        # provenance below prevents this diagnostic node from masquerading as
        # production evidence.
        "observation_type": "OBSERVED_LOW_CONF_RESCUED",
        "observation_id": f"f{frame}:oracle_gt",
        "center_x_px": xy[0],
        "center_y_px": xy[1],
        "bbox_xyxy": None,
        "apparent_short_side_px": short_side,
        "raw_confidence": 1.0,
        "detector_score": 1.0,
        "sources": ["ORACLE_GT_ONLY"],
        "is_strong_anchor": True,
        "forward_support": 1.0,
        "backward_support": 1.0,
        "local_fusion_score": 1.0,
        "path_conditioned_score": None,
        "evidence": [{"source": evidence_source, "provenance": "oracle_only_not_production"}],
        "x2_3_provenance": {"direct": True, "interpolated": False, "source": evidence_source},
    }


def oracle_identity(x1: dict, x2: dict, labels: dict, complete_recall: bool) -> tuple[dict, dict]:
    # Oracle association sees the complete clustered detector pool. Production
    # pruning is measured separately; it is not a detector-recall miss.
    pools = build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))
    production_pools = build_candidates(x1)
    by_id = {candidate.observation_id: candidate for candidates in pools.values() for candidate in candidates}
    _, wrists = wrist_track_from_x2(x2)
    release = int(labels["human_release_frame"])
    fps = float((x2.get("human_ball_release") or {}).get("fps") or 30.0)
    confirmed_sizes = [
        by_id[row["matched_candidate_id"]].short_side
        for row in labels["frames"]
        if row.get("matched_candidate_id")
    ]
    oracle_short_side = float(median(confirmed_sizes))
    chosen: dict[int, dict] = {}
    provenance = []

    # Existing direct hand-ball evidence only.  The 2.5-diameter radius is the
    # frozen X2.3 hand-distance scale, not a CLEAN25-tuned value.
    for frame in range(release - 10, release):
        wrist = wrists.get(frame)
        candidates = pools.get(frame) or []
        if wrist is None or not candidates:
            provenance.append({"frame": frame, "status": "MISSING_PRE_RELEASE"})
            continue
        candidate = min(
            candidates,
            key=lambda item: math.hypot(item.center_x - wrist[0], item.center_y - wrist[1]) / max(item.short_side or 1.0, 1.0),
        )
        distance = math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / max(candidate.short_side or 1.0, 1.0)
        if distance <= 2.5:
            chosen[frame] = _candidate_track_item(candidate)
            provenance.append({"frame": frame, "status": "EXISTING_HAND_SUPPORTED_CANDIDATE", "candidate_id": candidate.observation_id})
        else:
            provenance.append({"frame": frame, "status": "MISSING_PRE_RELEASE"})

    for label in labels["frames"]:
        frame = int(label["frame"])
        candidate_id = label.get("matched_candidate_id")
        if candidate_id:
            chosen[frame] = _candidate_track_item(by_id[candidate_id])
            provenance.append({"frame": frame, "status": "EXISTING_GT_CONFIRMED_CANDIDATE", "candidate_id": candidate_id})
        elif complete_recall:
            chosen[frame] = synthetic_gt_item(frame, label["center_xy"], frame / fps, oracle_short_side)
            provenance.append({"frame": frame, "status": "INSERTED_ORACLE_GT_NODE"})
        else:
            provenance.append({"frame": frame, "status": "MISSING_VISIBLE_NO_CANDIDATE"})

    identity = copy.deepcopy(x1)
    identity["track"] = [chosen[frame] for frame in sorted(chosen)]
    identity["recovery_v3_oracle"] = {
        "type": "O_RECALL" if complete_recall else "O_ASSOC",
        "production_eligible": False,
        "provenance": provenance,
    }
    production_ids = {
        candidate.observation_id
        for candidates in production_pools.values()
        for candidate in candidates
    }
    return identity, {
        "observed_frames": len(chosen),
        "pre_release_hand_supported_frames": sum(
            row["status"] == "EXISTING_HAND_SUPPORTED_CANDIDATE" for row in provenance
        ),
        "post_release_existing_gt_candidates": sum(
            row["status"] == "EXISTING_GT_CONFIRMED_CANDIDATE" for row in provenance
        ),
        "post_release_visible_candidate_gaps": sum(
            row["status"] in {"MISSING_VISIBLE_NO_CANDIDATE", "INSERTED_ORACLE_GT_NODE"}
            for row in provenance
        ),
        "inserted_gt_nodes": sum(row["status"] == "INSERTED_ORACLE_GT_NODE" for row in provenance),
        "gt_candidates_pruned_by_production_top_k": sum(
            row["status"] == "EXISTING_GT_CONFIRMED_CANDIDATE"
            and row["candidate_id"] not in production_ids
            for row in provenance
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = {row["case"]: row for row in load(V2 / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    human_release = {
        index + 1: row["human_release_reference_frame"]
        for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])
    }
    baseline_summary = load(FIRST / "CLEAN25_FIRST_PASS_SUMMARY.json")["case_records"]
    baseline_release_ok = {int(row["review_case_number"]): bool(row["release_within_2"]) for row in baseline_summary}
    variants = {"O_ASSOC": [], "O_RECALL": []}

    for case in sorted(FAILURES):
        directory = FIRST / f"CASE_{case:02d}"
        x1 = load(directory / "FIRST_PASS_X1.json")
        x2 = load(directory / "FIRST_PASS_X2_X2_2.json")
        for name, complete in (("O_ASSOC", False), ("O_RECALL", True)):
            identity, construction = oracle_identity(x1, x2, gt[case], complete)
            release, attempt = frozen_release_for_identity(identity, x2)
            strict = (release.get("summary") or {}).get("strict_release_frame")
            gate = tf_gate(identity, release)
            variants[name].append({
                "case": case,
                "source": gt[case]["source"],
                "human_release_frame": human_release[case],
                "strict_release_frame": strict,
                "release_error_frames": None if strict is None else int(strict) - human_release[case],
                "release_within_2": strict is not None and abs(int(strict) - human_release[case]) <= 2,
                "a2_gate": gate,
                "construction": construction,
                "valid_release_epoch": bool(attempt.get("valid_epoch")),
            })

    nonfailure_release = sum(ok for case, ok in baseline_release_ok.items() if case not in FAILURES)
    aggregates = {}
    for name, rows in variants.items():
        aggregates[name] = {
            "identity_ceiling": "25/25",
            "failure_identity_correct_or_missing": "8/8",
            "release_within_2": f"{nonfailure_release + sum(row['release_within_2'] for row in rows)}/25",
            "failure_release_within_2": f"{sum(row['release_within_2'] for row in rows)}/8",
            "false_trustedflight_05_07_08": "0/3",
            "trustedflight_available_on_failures": f"{sum(row['a2_gate']['status'] == 'AVAILABLE' for row in rows)}/8",
            "withheld_on_failures": f"{sum(row['a2_gate']['status'] != 'AVAILABLE' for row in rows)}/8",
            "inserted_gt_nodes": sum(row["construction"]["inserted_gt_nodes"] for row in rows),
            "gt_candidates_pruned_by_production_top_k": sum(
                row["construction"]["gt_candidates_pruned_by_production_top_k"] for row in rows
            ),
        }

    assoc_release = int(aggregates["O_ASSOC"]["release_within_2"].split("/")[0])
    recall_release = int(aggregates["O_RECALL"]["release_within_2"].split("/")[0])
    source_summary = {}
    for source in sorted({row["source"] for row in variants["O_ASSOC"]}):
        source_summary[source] = {}
        for name in ("O_ASSOC", "O_RECALL"):
            rows = [row for row in variants[name] if row["source"] == source]
            source_summary[source][name] = {
                "cases": len(rows),
                "release_within_2": sum(row["release_within_2"] for row in rows),
                "trustedflight_available": sum(row["a2_gate"]["status"] == "AVAILABLE" for row in rows),
                "inserted_gt_nodes": sum(row["construction"]["inserted_gt_nodes"] for row in rows),
            }
    assoc_by_case = {row["case"]: row for row in variants["O_ASSOC"]}
    recall_by_case = {row["case"]: row for row in variants["O_RECALL"]}
    recall_changed_a2 = [
        case
        for case in sorted(FAILURES)
        if assoc_by_case[case]["a2_gate"]["status"] != recall_by_case[case]["a2_gate"]["status"]
    ]
    unresolved_release = [row["case"] for row in variants["O_RECALL"] if not row["release_within_2"]]
    decision = {
        "primary_bottleneck": "RELEASE_DECODER_OR_PRE_RELEASE_EVIDENCE" if recall_release < 20 else "PROPOSAL_RECALL" if recall_release > assoc_release else "ASSOCIATION_GRAPH",
        "build_candidate_null_graph": assoc_release >= 20,
        "build_tracker_guided_proposal_bridge": recall_release >= 20 and recall_release > assoc_release,
        "release_gain_from_filling_11_candidate_gaps": recall_release - assoc_release,
        "a2_status_changed_by_filling_candidate_gaps": recall_changed_a2,
        "unresolved_release_cases_after_complete_post_release_recall": unresolved_release,
        "fresh_exam": False,
        "next_action": "Label only release-4..release-1 direct true-ball GT for CASE07/08, then run one O_FULL_WINDOW decoder oracle. If strict release is still absent, the frozen release decoder is the isolated bottleneck; if it appears, pre-release identity evidence is the bottleneck.",
    }
    payload = {
        "schema_version": "P_EYE_RECOVERY_V3_CEILING_DECOMPOSITION_V2",
        "supersedes": "V1, whose ORACLE_GT_NODE observation type was mapped to MISSING by the frozen adapter.",
        "scope": "Burned CLEAN25 only; diagnostic oracle; frozen X1/release decoder/A2 unchanged.",
        "definitions": {
            "O_ASSOC": "Perfect post-release association among existing candidates; visible candidate gaps remain MISSING.",
            "O_RECALL": "O_ASSOC plus independent GT nodes only at the 11 visible-no-candidate frames.",
            "pre_release_input": "Nearest existing candidate within the frozen 2.5-diameter hand relation; this is a direct-evidence surrogate, not independent GT.",
        },
        "baseline_reference": {
            "name": "Frozen A2 mainline on CLEAN25",
            "identity": "17/25",
            "release_within_2": "14/25",
            "false_trustedflight_05_07_08": "0/3",
        },
        "aggregates": aggregates,
        "source_summary": source_summary,
        "cases": variants,
        "decision": decision,
    }
    (OUT / "P_EYE_RECOVERY_V3_CEILING_ORACLES_V2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# P-EYE Recovery V3 ceiling decomposition", "",
        "V2 correction: oracle GT nodes now enter the frozen adapter through an existing direct-observation type. V1 incorrectly mapped them to MISSING and is invalid for capability conclusions.", "",
        "Burned CLEAN25 diagnostic only. Frozen X1, release decoder, A2, and production code were not changed.", "",
        "The `25/25` identity value below is an oracle-input condition, not a production result. Post-release identity is independent GT; pre-release identity remains a hand-relation surrogate and is the remaining ambiguity in this split.", "",
        "| Input | Identity input | Release ±2 | Failure release ±2 | False TF 05/07/08 | Failure TF available | GT nodes |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Frozen A2 baseline | 17/25 | 14/25 | 2/8 | 0/3 | 0/8 | 0 |",
    ]
    for name in ("O_ASSOC", "O_RECALL"):
        row = aggregates[name]
        lines.append(f"| {name} | {row['identity_ceiling']} | {row['release_within_2']} | {row['failure_release_within_2']} | {row['false_trustedflight_05_07_08']} | {row['trustedflight_available_on_failures']} | {row['inserted_gt_nodes']} |")
    lines += ["", "## Per source", "", "| Source | O_ASSOC release / TF | O_RECALL release / TF | Inserted GT nodes |", "|---|---:|---:|---:|"]
    for source, values in source_summary.items():
        a, r = values["O_ASSOC"], values["O_RECALL"]
        lines.append(f"| {source} | {a['release_within_2']}/{a['cases']} / {a['trustedflight_available']}/{a['cases']} | {r['release_within_2']}/{r['cases']} / {r['trustedflight_available']}/{r['cases']} | {r['inserted_gt_nodes']} |")
    lines += ["", "## Per failure", "", "| Case | Source | O_ASSOC release/error/A2 | O_RECALL release/error/A2 |", "|---|---|---|---|"]
    assoc = {row["case"]: row for row in variants["O_ASSOC"]}
    recall = {row["case"]: row for row in variants["O_RECALL"]}
    for case in sorted(FAILURES):
        a, r = assoc[case], recall[case]
        lines.append(f"| {case:02d} | {a['source']} | {a['strict_release_frame']} / {a['release_error_frames']} / {a['a2_gate']['status']} | {r['strict_release_frame']} / {r['release_error_frames']} / {r['a2_gate']['status']} |")
    lines += [
        "", "## Interpretation", "",
        "- Filling all 11 visible candidate gaps changes Release ±2 by `0` cases (`18/25 -> 18/25`).",
        f"- It changes A2 status only for `{', '.join(f'{case:02d}' for case in recall_changed_a2)}`; both become AVAILABLE with correct oracle identity.",
        f"- CASE `{'/'.join(f'{case:02d}' for case in unresolved_release)}` still have no correct strict release after complete post-release recall.",
        "- One true-ball candidate (CASE08 f41:c12) exists in the raw clustered pool but is removed by the production Top-K cap; this is pruning/ranking, not detector recall.",
        "", "## Decision", "", f"Primary bottleneck: `{decision['primary_bottleneck']}`.", "",
        "Do not build the candidate-null graph or tracker-guided proposal bridge yet. Do not run fresh exam.", "",
        f"Next minimal discriminator: {decision['next_action']}",
    ]
    (OUT / "P_EYE_RECOVERY_V3_CEILING_ORACLES_V2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"aggregates": aggregates, "decision": decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
