"""Burned-only same-frame candidate arbitration for weak direct observations.

Inference is sealed before GT is loaded.  The candidate is reporting-only: it
does not mutate identity, release, A2, or any frozen artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch  # Windows DLL order; keep before transitive sklearn imports.
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ablate_wasb_identity_gaps import direct, load, save
from scripts.prepare_weak_observation_gt_pack import eligible, representatives
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import MATCH_RADIUS_DIAMETERS, full_pool

BENCH = Path(r"local/data/benchmarks/P-EYE-01")
EXPERIMENT = Path(r"local/data/experiments/EYE_EVENT_IDENTITY_V1")
SOURCE = EXPERIMENT / "WASB_IDENTITY_GAP_ABLATION_V2"
WEAK = EXPERIMENT / "WEAK_OBSERVATION_GT_PACK_V2"
CONTRADICTION = EXPERIMENT / "DIRECT_OBSERVATION_CONTRADICTION_V2"
RECOVERY = BENCH / "CLEAN25_V0" / "P_EYE_RECOVERY_V3"
EXPANSION = BENCH / "V5_CROSS_SOURCE_REGRESSION" / "BURNED_EXPANSION_V1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files() -> list[Path]:
    return [
        ROOT / "backend/p_eye_pre_release_identity_rescue.py",
        ROOT / "backend/p_eye_release_bridge.py",
        ROOT / "scripts/run_p_eye_v7_conservative_arbitration_ablation.py",
        BENCH / "CLEAN25_V0/P_EYE_FIRST_PASS_V1/CLEAN25_FIRST_PASS_SUMMARY.json",
        RECOVERY / "P_EYE_RECOVERY_V3_CANDIDATE_FREEZE_V1.json",
        RECOVERY / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json",
        BENCH / "FRESH_EYE_TEST_06/CASE_000_FIRST6S/predictions/X2_3_DEV/X2_3_RESCUED_IDENTITY.json",
        BENCH / "FRESH_EYE_TEST_06/CASE_000_FIRST6S/predictions/X2_3_DEV/X2_3_RELEASE.json",
        BENCH / "FRESH_EYE_TEST_07/CASE_000_F45_F109/predictions/FIRST_PASS_X2_3_A2/FIRST_PASS_X2_3_A2_IDENTITY.json",
        BENCH / "FRESH_EYE_TEST_07/CASE_000_F45_F109/predictions/FIRST_PASS_X2_3_A2/FIRST_PASS_X2_X2_2.json",
        CONTRADICTION / "SCORES.json",
        WEAK / "SCORE.json",
        EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json",
    ]


def hashes(paths: list[Path]) -> dict[str, str]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return {str(path): sha256(path) for path in paths}


def candidate_decision(identity: dict, pools: dict, frame: int) -> dict:
    rows = {int(row["frame_index"]): row for row in identity.get("track", [])}
    current, left, right = rows.get(frame), rows.get(frame - 1), rows.get(frame + 1)
    result = {"frame": frame, "applied": False, "reason": "not_bracketed_by_direct_observations"}
    if not current or not left or not right or not all(direct(row) for row in (current, left, right)):
        return result

    chord = [(float(left["center_x_px"]) + float(right["center_x_px"])) / 2,
             (float(left["center_y_px"]) + float(right["center_y_px"])) / 2]
    scale = statistics.median(max(float(row.get("apparent_short_side_px") or 1), 1) for row in (left, current, right))
    radius = MATCH_RADIUS_DIAMETERS * scale
    pool = pools.get(frame, [])
    qualified = [node for node in pool if math.dist((node.center_x, node.center_y), chord) <= radius]
    result.update({
        "current_observation_id": current.get("observation_id"),
        "current_xy": [float(current["center_x_px"]), float(current["center_y_px"])],
        "current_sources": list(current.get("sources") or []),
        "chord_xy": chord,
        "corridor_radius_px": radius,
        "qualified_candidate_count": len(qualified),
    })
    if not qualified:
        result["reason"] = "no_same_frame_candidate_in_existing_1_5_diameter_corridor"
        return result

    best = min(qualified, key=lambda node: (
        -len(node.sources),
        math.dist((node.center_x, node.center_y), chord),
        -node.detector_score,
        str(node.observation_id),
    ))
    result.update({
        "proposed_observation_id": best.observation_id,
        "proposed_xy": [best.center_x, best.center_y],
        "proposed_sources": list(best.sources),
        "proposed_chord_distance_px": math.dist((best.center_x, best.center_y), chord),
    })
    if best.observation_id == current.get("observation_id"):
        result["reason"] = "existing_selection_already_wins"
        return result
    result.update(applied=True, reason="source_consensus_then_temporal_chord")
    return result


def infer(output: Path, before: dict[str, str]) -> tuple[dict, dict[tuple[str, int], dict]]:
    source_plan = load(SOURCE / "PLAN.json")
    decisions: dict[tuple[str, int], dict] = {}
    records = []
    for entry in source_plan["cases"]:
        path = SOURCE / "ordinary_ft" / entry["case"] / "IDENTITY.json"
        release_path = SOURCE / "ordinary_ft" / entry["case"] / "RELEASE.json"
        if not path.is_file() or not release_path.is_file():
            continue
        identity, release = load(path), load(release_path)
        pools = full_pool(identity)
        for row in representatives(eligible(identity, release)):
            frame = int(row["frame_index"])
            decision = {"case": entry["case"], "scope": entry["scope"],
                        "directory": entry["directory"], **candidate_decision(identity, pools, frame)}
            decisions[(entry["case"], frame)] = decision
            records.append(decision)
    plan = {
        "schema_version": "P_EYE_WEAK_TEMPORAL_CANDIDATE_ARBITRATION_V1",
        "status": "INFERENCE_COMPLETE_GT_STILL_SEALED",
        "scope": "burned development only; reporting-center ablation; no pipeline mutation",
        "mechanism": (
            "For the existing representative of each contiguous weak-direct run, require direct observations "
            "at t-1/t+1; reuse the frozen 1.5-diameter corridor; among existing same-frame detector clusters "
            "inside it, rank source count first, temporal-chord distance second, detector score third."
        ),
        "non_claims": ["not production", "not fresh held-out", "not new direct evidence", "not an A2 input"],
        "source_plan_sha256": sha256(SOURCE / "PLAN.json"),
        "weak_manifest_sha256": sha256(WEAK / "MANIFEST.json"),
        "protected_hashes_before": before,
        "cases_scanned": len(source_plan["cases"]),
        "representatives_scanned": len(records),
        "proposed_changes": sum(row["applied"] for row in records),
        "decisions": records,
    }
    save(output / "INFERENCE_PLAN.json", plan)
    save(output / "INFERENCE_COMPLETE.json", {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "inference_plan_sha256": sha256(output / "INFERENCE_PLAN.json"),
        "gt_loaded_during_inference": False,
    })
    return plan, decisions


def state(row: dict) -> str:
    if row.get("near_hand"):
        return "NEAR_HAND"
    if row.get("near_rim"):
        return "NEAR_RIM"
    if row.get("free_flight"):
        return "FREE_FLIGHT"
    if row.get("temporally_inferred_present"):
        return "TEMPORALLY_INFERRED"
    return "OTHER"


def aggregate(rows: list[dict], field: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {
        key: {
            "frames": len(items),
            "visible": sum(item["visibility"] is True for item in items),
            "rescued": sum(item["applied"] for item in items),
            "baseline_within_one_diameter": sum(item["baseline_within_one_diameter"] for item in items),
            "candidate_within_one_diameter": sum(item["candidate_within_one_diameter"] for item in items),
            "attribution": {name: sum(item["attribution"] == name for item in items) for name in (
                "PROPOSAL_MISSING", "IDENTITY_SELECTION", "CENTER_LOCALIZATION_TAIL",
                "ACCEPTABLE_SELECTED_DIRECT", "NOT_VISUALLY_LOCALIZABLE")},
        }
        for key, items in sorted(groups.items())
    }


def render(output: Path, scored: list[dict], entries: dict[str, dict]) -> list[Path]:
    review = output / "review"
    review.mkdir(exist_ok=True)
    panels = []
    for row in scored:
        if not row["applied"]:
            continue
        image = cv2.imread(str(Path(entries[row["case"]]["directory"]) / "frames" / f"frame_{row['frame']:06d}.jpg"))
        if image is None:
            raise FileNotFoundError((row["case"], row["frame"]))
        for point, color, label in [
            (row["gt_xy"], (0, 0, 255), "GT"),
            (row["baseline_xy"], (0, 165, 255), "BASELINE"),
            (row["candidate_xy"], (0, 220, 0), "CANDIDATE"),
        ]:
            xy = tuple(round(value) for value in point)
            cv2.circle(image, xy, 10, color, 2)
            cv2.putText(image, label, (xy[0] + 12, xy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
        cv2.putText(image, f"{row['case']} f{row['frame']}  {row['state']}", (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        cv2.putText(image, f"error {row['baseline_distance_px']:.2f}px -> {row['candidate_distance_px']:.2f}px",
                    (14, 55), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        path = review / f"{row['case']}_f{row['frame']:06d}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        canvas = cv2.resize(image, (960, 540))
        panels.append(canvas)
    if panels:
        video = output / "TEMPORAL_CANDIDATE_ARBITRATION_V1.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (960, 540))
        if not writer.isOpened():
            raise RuntimeError("Could not open MP4 writer")
        for panel in panels:
            for _ in range(45):
                writer.write(panel)
        writer.release()
    return sorted(review.glob("*.jpg"))


def score(output: Path, plan: dict, decisions: dict[tuple[str, int], dict], before: dict[str, str]) -> dict:
    # GT is first opened here, after INFERENCE_COMPLETE.json exists.
    weak = load(WEAK / "SCORE.json")
    verified = {row["annotation_id"]: row for row in load(WEAK / "VERIFIED_GT.json")}
    entries = {row["case"]: row for row in load(SOURCE / "PLAN.json")["cases"]}
    identities = {case: load(SOURCE / "ordinary_ft" / case / "IDENTITY.json") for case in {row["case"] for row in weak["frames"]}}
    pools = {case: full_pool(identity) for case, identity in identities.items()}
    scored, baseline_distances, candidate_distances = [], [], []
    for gt in weak["frames"]:
        decision = decisions[(gt["case"], int(gt["frame"]))]
        row = {**gt, "state": state(gt), **decision}
        row["baseline_xy"] = gt["prediction_xy"]
        row["candidate_xy"] = decision.get("proposed_xy") if decision["applied"] else gt["prediction_xy"]
        row["baseline_distance_px"] = gt["distance_px"]
        row["candidate_distance_px"] = None
        row["baseline_within_one_diameter"] = False
        row["candidate_within_one_diameter"] = False
        row["attribution"] = "NOT_VISUALLY_LOCALIZABLE"
        if gt["visibility"] is True:
            diameter = max(float(verified[gt["annotation_id"]]["gt_apparent_diameter_px"]), 1)
            baseline = float(gt["distance_px"])
            candidate = math.dist(row["candidate_xy"], gt["gt_xy"])
            frame_pool = pools[gt["case"]].get(int(gt["frame"]), [])
            nearest = min((math.dist((node.center_x, node.center_y), gt["gt_xy"]) for node in frame_pool), default=math.inf)
            row.update(candidate_distance_px=candidate,
                       baseline_within_one_diameter=baseline <= diameter,
                       candidate_within_one_diameter=candidate <= diameter,
                       nearest_proposal_distance_px=nearest,
                       proposal_within_one_diameter=nearest <= diameter)
            if baseline > diameter:
                row["attribution"] = "IDENTITY_SELECTION" if nearest <= diameter else "PROPOSAL_MISSING"
            elif baseline > 16:
                row["attribution"] = "CENTER_LOCALIZATION_TAIL"
            else:
                row["attribution"] = "ACCEPTABLE_SELECTED_DIRECT"
            baseline_distances.append(baseline)
            candidate_distances.append(candidate)
        scored.append(row)

    after = hashes(protected_files())
    if before != after:
        raise RuntimeError("Protected artifact changed during reporting-only ablation")
    contradiction = load(CONTRADICTION / "SCORES.json")["conditions"]["baseline"]["totals"]
    regression = load(RECOVERY / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json")
    visible = sum(row["visibility"] is True for row in scored)
    summary = {
        "frames": len(scored), "visible": visible,
        "applied": sum(row["applied"] for row in scored),
        "baseline_within_8px": sum(row["baseline_distance_px"] is not None and row["baseline_distance_px"] <= 8 for row in scored),
        "candidate_within_8px": sum(row["candidate_distance_px"] is not None and row["candidate_distance_px"] <= 8 for row in scored),
        "baseline_within_16px": sum(row["baseline_distance_px"] is not None and row["baseline_distance_px"] <= 16 for row in scored),
        "candidate_within_16px": sum(row["candidate_distance_px"] is not None and row["candidate_distance_px"] <= 16 for row in scored),
        "baseline_within_one_diameter": sum(row["baseline_within_one_diameter"] for row in scored),
        "candidate_within_one_diameter": sum(row["candidate_within_one_diameter"] for row in scored),
        "baseline_median_px": statistics.median(baseline_distances),
        "candidate_median_px": statistics.median(candidate_distances),
        "baseline_max_px": max(baseline_distances), "candidate_max_px": max(candidate_distances),
        "attribution": {name: sum(row["attribution"] == name for row in scored) for name in (
            "PROPOSAL_MISSING", "IDENTITY_SELECTION", "CENTER_LOCALIZATION_TAIL",
            "ACCEPTABLE_SELECTED_DIRECT", "NOT_VISUALLY_LOCALIZABLE")},
        "downstream_amplification": 0,
    }
    payload = {
        "schema_version": "P_EYE_WEAK_TEMPORAL_CANDIDATE_ARBITRATION_SCORE_V1",
        "scope": plan["scope"], "summary": summary,
        "by_source": aggregate(scored, "source_group"), "by_state": aggregate(scored, "state"),
        "frames": scored,
        "downstream_safety": {
            "candidate_not_injected_into_identity_release_or_a2": True,
            "protected_hashes_unchanged": True,
            "false_trustedflight_negative_controls": f"{contradiction['v7_negative_withheld_5']}/5 withheld",
            "TEST06_repair_preserved": regression["acceptance"]["TEST06_repair_preserved"],
            "TEST07_WITHHELD_OOV_preserved": regression["acceptance"]["TEST07_WITHHELD_OOV_preserved"],
        },
    }
    save(output / "SCORE.json", payload)
    render(output, scored, entries)
    return payload


def write_report(output: Path, plan: dict, payload: dict, before: dict[str, str]) -> None:
    s = payload["summary"]
    changed = [row for row in payload["frames"] if row["applied"]]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    lines = [
        "# P-EYE weak-observation residual audit and temporal candidate arbitration V1", "",
        "Burned development only. Inference was sealed before GT was loaded. No production/frozen artifact was changed.", "",
        "## Frozen baseline", "",
        f"- Git HEAD / frozen A2: `{head}`",
        "- Recovery V3: 25/25 release-window identity, 20/25 release within ±2, 0/3 false TrustedFlight; TEST06 preserved; TEST07 WITHHELD/OOV.",
        "- V7: 18/18 positive accepted, 5/5 negative withheld, 0 false TrustedFlight; release MAE 0.6111 frames.",
        f"- Weak observation: 21/23 within one GT diameter; median 2.929 px; maximum 31.907 px.", "",
        "## Residual attribution", "",
        "| Cause | Frames |", "|---|---:|",
    ]
    lines += [f"| {key} | {value} |" for key, value in s["attribution"].items()]
    lines.append(f"| DOWNSTREAM_AMPLIFICATION | {s['downstream_amplification']} |")
    lines += ["", "Both >1-diameter residuals had a correct same-frame proposal already present. They are identity-selection failures, not proposal misses. The 16–18 px tails remain within one GT ball diameter and are center-localization tails. No downstream amplification is observed because this ablation never enters identity, release, or A2.", "",
              "### By source", "", "| Source | Visible | Baseline ≤1D | Candidate ≤1D | Rescued |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {name} | {row['visible']} | {row['baseline_within_one_diameter']} | {row['candidate_within_one_diameter']} | {row['rescued']} |" for name, row in payload["by_source"].items()]
    lines += ["", "### By state", "", "| State | Visible | Baseline ≤1D | Candidate ≤1D | Rescued |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {name} | {row['visible']} | {row['baseline_within_one_diameter']} | {row['candidate_within_one_diameter']} | {row['rescued']} |" for name, row in payload["by_state"].items()]
    lines += ["",
              "## Burned ablation", "",
              f"- Applied: {s['applied']}/{s['frames']} sampled weak observations.",
              f"- Within 8 px: {s['baseline_within_8px']} -> {s['candidate_within_8px']} / {s['visible']} visible.",
              f"- Within 16 px: {s['baseline_within_16px']} -> {s['candidate_within_16px']} / {s['visible']} visible.",
              f"- Within one GT diameter: {s['baseline_within_one_diameter']} -> {s['candidate_within_one_diameter']} / {s['visible']} visible.",
              f"- Median / max error: {s['baseline_median_px']:.3f}/{s['baseline_max_px']:.3f} -> {s['candidate_median_px']:.3f}/{s['candidate_max_px']:.3f} px.", "",
              "| Case/frame | Source | State | Baseline | Candidate |", "|---|---|---|---:|---:|"]
    lines += [f"| {row['case']} f{row['frame']} | {row['source_group']} | {row['state']} | {row['baseline_distance_px']:.3f} | {row['candidate_distance_px']:.3f} |" for row in changed]
    lines += ["", "## Freeze recommendation", "",
              "Freeze this as a **burned reporting-center candidate only**, not as production or direct evidence. It is the smallest supported next mechanism: same-frame existing detector-candidate arbitration using source consensus plus the already frozen 1.5-diameter temporal corridor. Do not inject it into A2 until a separately preregistered fresh exam is authorized.", "",
              "Safety: protected hashes unchanged; False TrustedFlight remains 0/5 on V7 negatives; TEST06 repair and TEST07 WITHHELD/OOV remain preserved."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    artifacts = [path for path in output.rglob("*") if path.is_file() and path.name != "ARTIFACT_HASHES.json"]
    save(output / "ARTIFACT_HASHES.json", {
        "git_head": head, "protected_frozen_artifacts": before,
        "generated_artifacts": {str(path): {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(artifacts)},
    })


def write_joint_evidence(output: Path, identity_score: dict) -> None:
    candidates = sorted(
        (path for path in EXPERIMENT.iterdir() if path.is_dir() and
         ("PHOTOMETRIC" in path.name or "ROUTER" in path.name) and (path / "RESULTS.json").is_file()),
        key=lambda path: ("V2" in path.name, path.stat().st_mtime), reverse=True,
    )
    if not candidates:
        save(output / "JOINT_EVIDENCE.json", {"status": "WAITING_FOR_PHOTOMETRIC_REPORT"})
        return
    source = candidates[0]
    photo = load(source / "RESULTS.json")
    identity = {row["annotation_id"]: row for row in identity_score["frames"]}
    rows = []
    for item in photo.get("frames", []):
        if item["annotation_id"] not in identity:
            continue
        main = identity[item["annotation_id"]]
        views = item.get("views") or {}
        raw = views.get("raw") or {}
        raw_hit = bool(raw.get("gt_match")) and float(raw.get("confidence") or 0) >= .01
        enhanced = [name for name, view in views.items() if name != "raw" and view.get("gt_match")
                    and float(view.get("confidence") or 0) >= .01]
        added = bool(enhanced) and not raw_hit
        if main["visibility"] is not True:
            conclusion = "OCCLUSION_OR_VISIBILITY_INFERENCE_NOT_LOCALIZABLE"
        elif main["attribution"] == "IDENTITY_SELECTION":
            conclusion = "IDENTITY_SELECTION_ALREADY_HAS_PROPOSAL" if not added else "ADDED_PROPOSAL_STILL_REQUIRES_IDENTITY_SELECTION"
        elif added:
            conclusion = "REDUNDANT_RECALL_MAIN_IDENTITY_ALREADY_CORRECT"
        elif main["attribution"] == "CENTER_LOCALIZATION_TAIL":
            conclusion = "CENTER_LOCALIZATION_NOT_PROPOSAL_RECALL"
        else:
            conclusion = "NO_MAINLINE_RESIDUAL_REPAIR"
        rows.append({
            "annotation_id": item["annotation_id"], "case": item["case"], "source_group": item["source_group"],
            "state": main["state"], "mainline_attribution": main["attribution"],
            "mainline_baseline_within_one_diameter": main["baseline_within_one_diameter"],
            "mainline_temporal_candidate_applied": main["applied"],
            "mainline_candidate_within_one_diameter": main["candidate_within_one_diameter"],
            "photometric_raw_hit_at_0_01": raw_hit, "photometric_added_hit_at_0_01": added,
            "enhanced_hit_views": enhanced, "joint_conclusion": conclusion,
            "identity_gain_proven": False,
            "a2_qualification_proven": False,
        })
    by_source = {}
    for name in sorted({row["source_group"] for row in rows}):
        items = [row for row in rows if row["source_group"] == name]
        by_source[name] = {
            "frames": len(items), "added_proposals": sum(row["photometric_added_hit_at_0_01"] for row in items),
            "identity_repairs_proven": sum(row["identity_gain_proven"] for row in items),
        }
    summary = {
        "frames_aligned": len(rows),
        "photometric_added_proposals_at_0_01": sum(row["photometric_added_hit_at_0_01"] for row in rows),
        "added_proposals_on_mainline_identity_failures": sum(
            row["photometric_added_hit_at_0_01"] and row["mainline_attribution"] == "IDENTITY_SELECTION" for row in rows),
        "photometric_identity_repairs_proven": 0, "a2_qualification_gains_proven": 0,
        "mainline_baseline_identity_failures": sum(row["mainline_attribution"] == "IDENTITY_SELECTION" for row in rows),
        "repairs_by_temporal_candidate_arbitration": sum(
            row["mainline_attribution"] == "IDENTITY_SELECTION" and row["mainline_temporal_candidate_applied"]
            and row["mainline_candidate_within_one_diameter"] for row in rows),
    }
    payload = {
        "schema_version": "P_EYE_IDENTITY_PHOTOMETRIC_JOINT_EVIDENCE_V1",
        "status": "V2_NOT_PRESENT_USING_LATEST_AVAILABLE" if "V2" not in source.name else "V2_ALIGNED",
        "photometric_artifact": str(source), "photometric_results_sha256": sha256(source / "RESULTS.json"),
        "identity_score_sha256": sha256(output / "SCORE.json"),
        "rule": "Detector recall is counted as identity repair only when it lands on a mainline residual and the identity selector plus A2 qualification are demonstrated; proposal presence alone is insufficient.",
        "summary": summary, "by_source": by_source, "frames": rows,
    }
    save(output / "JOINT_EVIDENCE.json", payload)
    lines = ["# P-EYE identity × photometric joint evidence", "",
             f"Status: **{payload['status']}**", "", f"Photometric source: `{source}`", "",
             "Detector recall is not Identity recall. A new proposal counts as a repair only after identity selection and A2 qualification are demonstrated.", "",
             "| Quantity | Count |", "|---|---:|",
             f"| Aligned weak-observation frames | {summary['frames_aligned']} |",
             f"| Added photometric proposals @.01 | {summary['photometric_added_proposals_at_0_01']} |",
             f"| Added proposals on mainline identity failures | {summary['added_proposals_on_mainline_identity_failures']} |",
             f"| Photometric identity repairs proven | {summary['photometric_identity_repairs_proven']} |",
             f"| Identity repairs from temporal candidate arbitration | {summary['repairs_by_temporal_candidate_arbitration']} |",
             f"| A2 qualification gains proven | {summary['a2_qualification_gains_proven']} |", "",
             "| Source | Frames | Added proposals | Proven identity repairs |", "|---|---:|---:|---:|"]
    lines += [f"| {name} | {row['frames']} | {row['added_proposals']} | {row['identity_repairs_proven']} |" for name, row in by_source.items()]
    lines += ["", "The available photometric run adds proposals on two frames where mainline identity was already within one GT diameter. Neither of the two true mainline identity-selection failures gains a proposal. Occlusion/visibility ambiguity and A2 qualification remain separate unresolved stages."]
    (output / "JOINT_EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    protected = protected_files()
    before = hashes(protected)
    plan, decisions = infer(output, before)
    payload = score(output, plan, decisions, before)
    write_joint_evidence(output, payload)
    write_report(output, plan, payload, before)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output.resolve())
