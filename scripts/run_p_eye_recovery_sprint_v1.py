#!/usr/bin/env python3
"""Read-only recovery ablation over the frozen CLEAN25 first-pass artifacts.

This script never invokes the immutable first-pass runner and refuses to write
under P_EYE_FIRST_PASS_V1.  A1 is a local, wrist-conditioned alternative-path
selection; A2 is an evidence-sufficiency gate before TrustedFlight; A3 is both.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    build_candidates, frozen_release_for_identity, rescued_identity,
    search_hypotheses, wrist_track_from_x2,
)
from backend.p_eye_release_bridge import (
    PROVISIONAL_MINIMUM_SUPPORT_SECONDS,
    PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS,
    trusted_flight_identity_evidence,
)

FAILURES = {5, 7, 8, 11, 13, 14, 15, 16}
CONTROLS = {1, 6, 9, 17}
FALSE_TF = {5, 7, 8}
REGRESSION = {1, 2, 3, 4, 6, 9, 10, 12, 17, 18, 19, 20, 21, 22, 23, 24, 25}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def span(points: list[dict[str, Any]]) -> float:
    return max((dist((a["center_x_px"], a["center_y_px"]), (b["center_x_px"], b["center_y_px"])) for a in points for b in points), default=0.0)


def selected_by_frame(x1: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row["frame_index"]): row for row in x1.get("track") or []}


def relations(x2: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row["frame"]): row for row in (x2.get("human_ball_release") or {}).get("contact_state_sequence") or []}


def score(candidate: Any, wrist: tuple[float, float] | None, previous: Any | None) -> dict[str, float | None]:
    scale = max(float(candidate.short_side or 8.0), 1.0)
    hand = math.exp(-dist((candidate.center_x, candidate.center_y), wrist) / (2.0 * scale)) if wrist else None
    temporal = (float(candidate.forward_support) + float(candidate.backward_support)) / 2.0
    continuity = math.exp(-dist((candidate.center_x, candidate.center_y), (previous.center_x, previous.center_y)) / (5.0 * scale)) if previous else 0.5
    detector = 0.35 * float(candidate.detector_score) + 0.25 * temporal + (0.08 if len(candidate.sources) > 1 else 0.0)
    return {"detector": round(detector, 4), "appearance": None, "temporal": round(temporal, 4), "motion_continuity": round(continuity, 4), "hand_relation": round(hand, 4) if hand is not None else None}


def static_suspect(x1: dict[str, Any], x2: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    release = (x2.get("summary") or {}).get("strict_release_frame")
    if release is None:
        release = (x2.get("summary") or {}).get("pose_only_release_frame")
        if release is None:
            return False, {"reason": "no_pose_release_context"}
    track, rel = selected_by_frame(x1), relations(x2)
    frames = list(range(max(0, int(release) - 8), int(release) + 7))
    selected = [track[f] for f in frames if f in track]
    wrists = [rel[f]["wrist"] for f in frames if f in rel and rel[f].get("wrist")]
    if len(selected) < 4 or len(wrists) < 2:
        return False, {"reason": "insufficient_release_context"}
    scale = max(median([float(row.get("apparent_short_side_px") or 8.0) for row in selected]), 1.0)
    ball_span = span(selected) / scale
    early = [track[f] for f in range(int(release) + 1, int(release) + 8) if f in track]
    early_span = span(early) / scale
    wrist_span = max((dist(tuple(a), tuple(b)) for a in wrists for b in wrists), default=0.0) / scale
    detached = [float(rel[f].get("wrist_ball_distance_diameters") or 0.0) for f in frames if f in rel]
    evidence = {"ball_locus_span_diameters": round(ball_span, 4), "early_flight_locus_span_diameters": round(early_span, 4), "wrist_span_diameters": round(wrist_span, 4), "mean_hand_distance_diameters": round(mean(detached), 4) if detached else None}
    # State-aware: a still candidate is suspect only when the wrist has moved
    # substantially and the candidate has not remained hand-coupled.
    return (ball_span < 1.8 or early_span < 1.8) and wrist_span > 3.0 and (mean(detached) if detached else 0.0) > 1.4, evidence


def alternative_present(x1: dict[str, Any], x2: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    release = (x2.get("summary") or {}).get("strict_release_frame")
    if release is None:
        # For abstaining static locks use pose apex as the comparable local window.
        release = (x2.get("summary") or {}).get("pose_only_release_frame")
    if release is None:
        return False, []
    pools, rel = build_candidates(x1), relations(x2)
    hits = []
    for frame in range(max(min(pools), int(release) - 8), min(max(pools), int(release) + 1) + 1):
        wrist = rel.get(frame, {}).get("wrist")
        if not wrist:
            continue
        for candidate in pools.get(frame, []):
            d = dist((candidate.center_x, candidate.center_y), tuple(wrist)) / max(float(candidate.short_side or 8.0), 1.0)
            if d <= 2.0:
                hits.append({"frame": frame, "candidate_id": candidate.observation_id, "distance_diameters": round(d, 4), "sources": list(candidate.sources)})
    distinct = {row["frame"] for row in hits}
    return len(distinct) >= 3, hits


def a1_identity(x1: dict[str, Any], x2: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    # X2.3 already supplied a direct, hand-conditioned replacement.  Do not
    # reopen that resolved pre-release identity merely because the ball later
    # leaves view and a background locus becomes static.
    if (x1.get("x2_3_identity_rescue") or {}).get("triggered"):
        return None, {"triggered": False, "reason": "preserve_prior_direct_x2_3_rescue"}
    suspect, evidence = static_suspect(x1, x2)
    present, hits = alternative_present(x1, x2)
    if not (suspect and present):
        return None, {"triggered": False, "reason": "static_veto_not_supported" if not suspect else "no_multiframe_hand_supported_alternative", "static_evidence": evidence, "alternative_hits": hits}
    pools = build_candidates(x1)
    _, wrists = wrist_track_from_x2(x2)
    paths = search_hypotheses(x1, x2, pools, "A1")
    attempted = []
    for path in paths:
        identity = rescued_identity(x1, path, wrists, "state_aware_static_background_veto", evidence, "RECOVERY_A1", len(paths))
        try:
            release, attempt = frozen_release_for_identity(identity, x2)
        except (ValueError, KeyError):
            continue
        attempted.append((bool(attempt.get("valid_epoch")), float(path.score), identity, release))
    attempted.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not attempted:
        return None, {"triggered": True, "reason": "no_decoder_supported_alternative", "static_evidence": evidence, "alternative_hits": hits}
    _, _, identity, release = attempted[0]
    return identity, {"triggered": True, "reason": "state_aware_static_background_veto", "static_evidence": evidence, "alternative_hits": hits, "release": release}


def candidate_comparison(x1: dict[str, Any], x2: dict[str, Any]) -> list[dict[str, Any]]:
    release = (x2.get("summary") or {}).get("strict_release_frame") or (x2.get("summary") or {}).get("pose_only_release_frame")
    if release is None:
        return []
    pools, selected, rel = build_candidates(x1), selected_by_frame(x1), relations(x2)
    rows = []
    for frame in (max(0, int(release) - 3), int(release), int(release) + 3):
        wrist = rel.get(frame, {}).get("wrist")
        candidates = pools.get(frame, [])
        winner_id = selected.get(frame, {}).get("observation_id")
        winner = next((candidate for candidate in candidates if candidate.observation_id == winner_id), None)
        hand_best = min(candidates, key=lambda candidate: dist((candidate.center_x, candidate.center_y), tuple(wrist)) / max(float(candidate.short_side or 8.0), 1.0), default=None) if wrist else None
        previous = next((candidate for candidate in candidates if candidate.observation_id == selected.get(frame - 1, {}).get("observation_id")), None)
        def packed(candidate: Any | None) -> dict[str, Any] | None:
            if candidate is None:
                return None
            return {"candidate_id": candidate.observation_id, "sources": list(candidate.sources), "raw_confidence": round(float(candidate.raw_confidence), 4), "score_decomposition_posthoc": score(candidate, tuple(wrist) if wrist else None, previous)}
        rows.append({"frame": frame, "x1_winner": packed(winner), "hand_supported_alternative": packed(hand_best), "same_candidate": winner is not None and hand_best is not None and winner.observation_id == hand_best.observation_id})
    return rows


def tf_gate(identity: dict[str, Any], release: dict[str, Any]) -> dict[str, Any]:
    summary = release.get("summary") or {}
    strict = summary.get("strict_release_frame")
    if strict is None:
        return {"status": "WITHHELD", "reason": "missing_strict_release"}
    track = selected_by_frame(identity)
    fps = float((release.get("human_ball_release") or {}).get("fps") or 30.0)
    post_release = [track[frame] for frame in sorted(track) if frame > int(strict)]
    if not post_release:
        return {"status": "WITHHELD", "reason": "insufficient_direct_early_flight_observations", "direct_count": 0}
    start_time = float(post_release[0].get("timestamp") or post_release[0]["frame_index"] / fps)
    early_window = [
        row for row in post_release
        if float(row.get("timestamp") or row["frame_index"] / fps) - start_time
        <= PROVISIONAL_MINIMUM_SUPPORT_SECONDS + 1e-9
    ]
    early = [
        row for row in early_window
        if str(row.get("observation_type") or "").startswith("OBSERVED")
    ]
    if len(early) < 3:
        return {"status": "WITHHELD", "reason": "insufficient_direct_early_flight_observations", "direct_count": len(early)}
    raw = mean([float(row.get("raw_confidence") or 0.0) for row in early])
    scale = max(median([float(row.get("apparent_short_side_px") or 8.0) for row in early]), 1.0)
    motion = span(early) / scale
    interpolated = sum(
        str(row.get("observation_type") or "").startswith("INTERPOLATED")
        for row in early_window
    )
    multi_eye_fraction = sum(
        len(set(row.get("sources") or [])) >= 2 for row in early
    ) / len(early)
    high_confidence_multi_eye_slow_arc = (
        raw >= 0.50
        and multi_eye_fraction >= 0.75
        and motion >= 1.25
    )
    # Continuity/motion cannot substitute for direct basketball evidence.  A
    # low-confidence moving background trace therefore still cannot graduate.
    evidence = {
        "mean_raw_confidence": round(raw, 4),
        "early_motion_diameters": round(motion, 4),
        "early_multi_eye_fraction": round(multi_eye_fraction, 4),
        "interpolated_count": interpolated,
    }
    trajectory_sample = [
        early[round(index * (len(early) - 1) / (PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS - 1))]
        for index in range(PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS)
    ] if len(early) >= PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS else []
    trajectory_evidence = trusted_flight_identity_evidence(trajectory_sample) if trajectory_sample else None
    if trajectory_evidence is not None:
        evidence["abrupt_direction_reversal_count"] = trajectory_evidence[
            "abrupt_direction_reversal_count"
        ]
    if raw < 0.15 or (motion < 2.0 and not high_confidence_multi_eye_slow_arc):
        return {"status": "WITHHELD", "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence", **evidence}
    if trajectory_evidence is not None and trajectory_evidence["status"] == "WITHHELD":
        return {"status": "WITHHELD", "reason": trajectory_evidence["reason"], **evidence}
    return {"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient", **evidence}


def render_sheet(case_dir: Path, case: int, x1: dict[str, Any], x2: dict[str, Any], out: Path) -> None:
    release = (x2.get("summary") or {}).get("strict_release_frame")
    if release is None:
        release = (x2.get("summary") or {}).get("pose_only_release_frame") or 40
    pools = build_candidates(x1)
    selected, rel = selected_by_frame(x1), relations(x2)
    chosen = [max(0, int(release) - 6), max(0, int(release) - 3), int(release), int(release) + 2, int(release) + 5, int(release) + 8]
    tiles = []
    for frame in chosen:
        image = cv2.imread(str(case_dir / "frames" / f"frame_{frame:06d}.jpg"))
        if image is None:
            continue
        for index, candidate in enumerate(pools.get(frame, [])):
            point = (round(candidate.center_x), round(candidate.center_y))
            cv2.circle(image, point, 8, (0, 180, 255), 1)
            cv2.putText(image, str(index), point, cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 180, 255), 1, cv2.LINE_AA)
        row = selected.get(frame)
        if row:
            cv2.circle(image, (round(row["center_x_px"]), round(row["center_y_px"])), 13, (255, 255, 0), 2)
        wrist = rel.get(frame, {}).get("wrist")
        if wrist:
            cv2.drawMarker(image, (round(wrist[0]), round(wrist[1])), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(image, f"CASE {case:02d}  frame {frame}  all candidates=orange  X1=cyan  wrist=green", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(image, (480, 270)))
    if tiles:
        while len(tiles) < 6:
            tiles.append(tiles[-1].copy())
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:6])]))


def phase0(case: int, case_dir: Path, x1: dict[str, Any], x2: dict[str, Any], x3: dict[str, Any], x4: dict[str, Any]) -> dict[str, Any]:
    present, hits = alternative_present(x1, x2)
    suspect, static = static_suspect(x1, x2)
    x23 = load(case_dir / "FIRST_PASS_X2_3_A2_IDENTITY.json") if (case_dir / "FIRST_PASS_X2_3_A2_IDENTITY.json").is_file() else {}
    return {
        "case": case, "role": "FAIL" if case in FAILURES else "CONTROL" if case in CONTROLS else "REGRESSION",
        "classification": "TRUE_BALL_PRESENT_BUT_LOST" if present else "TRUE_BALL_NOT_IN_CANDIDATE_POOL",
        "classification_basis": "three_or_more pre-release frames with hand-supported clustered candidate" if present else "no three-frame hand-supported clustered candidate",
        "hand_supported_candidate_hits": hits,
        "candidate_score_comparisons": candidate_comparison(x1, x2),
        "static_false_target_evidence": static if suspect else None,
        "x1_winner": {"selected_observed_frames": (x1.get("summary") or {}).get("selected_observed_frames"), "track_range": [(x1.get("summary") or {}).get("track_start_frame"), (x1.get("summary") or {}).get("track_end_frame")]},
        "x2_3": {"triggered": (x23.get("x2_3_identity_rescue") or {}).get("triggered"), "outcome": (x23.get("x2_3_identity_rescue") or {}).get("rescue_outcome")},
        "downstream": {"x3_changed_x1_frames": (x3.get("summary") or {}).get("changed_from_x1_frame_count"), "x4_changed_x3_frames": (x4.get("summary") or {}).get("changed_from_x3_frame_count"), "x3_tf": (x3.get("summary") or {}).get("trusted_flight_x3_status"), "x4_tf": (x4.get("summary") or {}).get("trusted_flight_x4_status")},
        "false_trustedflight_forensics": None if case not in FALSE_TF else {"wrong_identity_start_frame": ((x2.get("summary") or {}).get("trusted_flight_frames") or [None])[0], "first_promotion": "X2.2 select_trusted_flight_candidate", "x3_action": "PRESERVED_X1" if not (x3.get("summary") or {}).get("changed_from_x1_frame_count") else "changed_track_but_retained_TrustedFlight", "x4_action": "PRESERVED_X3" if not (x4.get("summary") or {}).get("changed_from_x3_frame_count") else "changed_track_but_retained_TrustedFlight"},
    }


def development_checks(data: Path) -> dict[str, Any]:
    base = data.parent
    test06 = base / "FRESH_EYE_TEST_06" / "CASE_000_FIRST6S" / "predictions" / "X2_3_DEV"
    test07 = base / "FRESH_EYE_TEST_07" / "CASE_000_F45_F109" / "predictions" / "FIRST_PASS_X2_3_A2"
    result: dict[str, Any] = {}
    if (test06 / "X2_3_RESCUED_IDENTITY.json").is_file():
        identity, release = load(test06 / "X2_3_RESCUED_IDENTITY.json"), load(test06 / "X2_3_RELEASE.json")
        _, a1 = a1_identity(identity, release)
        result["TEST06"] = {"a1": {key: value for key, value in a1.items() if key != "release"}, "a2": tf_gate(identity, release), "pre_release_identity_preserved": a1.get("reason") == "preserve_prior_direct_x2_3_rescue"}
    if (test07 / "FIRST_PASS_X1.json").is_file():
        identity, release = load(test07 / "FIRST_PASS_X1.json"), load(test07 / "FIRST_PASS_X2_X2_2.json")
        replacement, a1 = a1_identity(identity, release)
        result["TEST07"] = {"a1_trigger": a1.get("triggered"), "a2_or_a3": tf_gate(replacement or identity, a1.get("release") or release), "out_of_view_false_trustedflight_prevented": tf_gate(replacement or identity, a1.get("release") or release).get("status") == "WITHHELD"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    data = args.data.resolve(); first = data / "P_EYE_FIRST_PASS_V1"
    out = (args.output or data / "P_EYE_RECOVERY_SPRINT_V1").resolve()
    if out == first or first in out.parents:
        raise RuntimeError("Recovery output must not be inside immutable P_EYE_FIRST_PASS_V1")
    labels = {int(row["clean_case_id"].rsplit("_", 1)[1]): row for row in load(data / "HUMAN_RELEASE_GT_V1.json")["labels"]}
    attribution, variants = [], {name: [] for name in ("A0", "A1", "A2", "A3")}
    for case in range(1, 26):
        directory = first / f"CASE_{case:02d}"
        x1, x2 = load(directory / "FIRST_PASS_X1.json"), load(directory / "FIRST_PASS_X2_X2_2.json")
        x3, x4 = load(directory / "FIRST_PASS_X3_X3_7.json"), load(directory / "FIRST_PASS_X4_X4_7.json")
        entry = phase0(case, directory, x1, x2, x3, x4); attribution.append(entry)
        if case in FAILURES:
            render_sheet(directory, case, x1, x2, out / "candidate_contact_sheets" / f"CASE_{case:02d}_candidates.png")
        identity, a1 = a1_identity(x1, x2)
        identities = {"A0": x1, "A1": identity or x1, "A2": x1, "A3": identity or x1}
        releases = {"A0": x2, "A1": a1.get("release") or x2, "A2": x2, "A3": a1.get("release") or x2}
        for name in variants:
            release = releases[name]; strict = (release.get("summary") or {}).get("strict_release_frame")
            gate = tf_gate(identities[name], release) if name in {"A2", "A3"} else {"status": (release.get("summary") or {}).get("trusted_flight_status"), "reason": "baseline_or_a1_no_survival_gate"}
            variants[name].append({"case": case, "release_frame": strict, "release_within_2": strict is not None and abs(int(strict) - int(labels[case]["human_release_reference_frame"])) <= 2, "a1": {k:v for k,v in a1.items() if k != "release"}, "tf_gate": gate, "identity_changed_frames": len((identities[name].get("x2_3_identity_rescue") or {}).get("rescued_frames") or []), "baseline_failure": case in FAILURES, "baseline_false_tf": case in FALSE_TF})
    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        failed = [row for row in rows if row["baseline_failure"]]
        regression = [row for row in rows if row["case"] in REGRESSION]
        return {"release_within_2": sum(bool(row["release_within_2"]) for row in rows), "changed_identity_cases": [row["case"] for row in rows if row["identity_changed_frames"]], "failed_case_identity_changed": sum(bool(row["identity_changed_frames"]) for row in failed), "regression_identity_changes": [row["case"] for row in regression if row["identity_changed_frames"]], "trustedflight_available": sum(row["tf_gate"]["status"] == "AVAILABLE" for row in rows), "abstentions_or_withheld": sum(row["tf_gate"]["status"] != "AVAILABLE" for row in rows), "false_tf_remaining_050708": [row["case"] for row in rows if row["case"] in FALSE_TF and row["tf_gate"]["status"] == "AVAILABLE"]}
    dev = development_checks(data)
    result = {"schema_version": "P_EYE_RECOVERY_SPRINT_V1", "first_pass_immutable": str(first), "note": "CLEAN25 is burned development/regression only; no first-pass files were modified.", "phase0": attribution, "ablations": {name: {"cases": rows, "aggregate": aggregate(rows)} for name, rows in variants.items()}, "development_checks": dev}
    save(out / "P_EYE_RECOVERY_ATTRIBUTION_V1.json", result)
    md = ["# P-EYE CLEAN25 Recovery Sprint V1", "", "CLEAN25 first pass was read only. CLEAN25 is a burned development/regression set in this report.", "", "## Root-cause classification", "", "| Case | Classification | Static X1 evidence | X2.3 | X3/X4 |", "|---|---|---|---|---|"]
    for row in attribution:
        if row["case"] in FAILURES | CONTROLS:
            md.append(f"| {row['case']:02d} | {row['classification']} | {'yes' if row['static_false_target_evidence'] else 'no'} | {row['x2_3']['outcome'] or 'not recorded'} | {row['downstream']['x3_tf']}/{row['downstream']['x4_tf']} |")
    md += ["", "## A0/A1/A2/A3", "", "| Variant | Release ±2 | Identity changes on failures | Regression identity changes | TF available | Abstain/withheld | False TF remaining 05/07/08 |", "|---|---:|---:|---|---:|---:|---|"]
    for name, rows in variants.items():
        a = aggregate(rows); md.append(f"| {name} | {a['release_within_2']}/25 | {a['failed_case_identity_changed']} | {a['regression_identity_changes']} | {a['trustedflight_available']}/25 | {a['abstentions_or_withheld']}/25 | {a['false_tf_remaining_050708']} |")
    md += ["", "A1 only executes when a static, hand-detached X1 locus and a three-frame hand-supported alternative coexist. A2 never promotes identity: it withholds TrustedFlight unless direct early-flight observations are sufficiently non-static. A3 combines both."]
    if dev:
        md += ["", "## Development checks", "", f"- TEST06 pre-release identity preserved: {dev.get('TEST06', {}).get('pre_release_identity_preserved')}", f"- TEST07 false TrustedFlight prevented after out-of-view: {dev.get('TEST07', {}).get('out_of_view_false_trustedflight_prevented')}"]
    (out / "P_EYE_RECOVERY_ATTRIBUTION_V1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({name: aggregate(rows) for name, rows in variants.items()}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
