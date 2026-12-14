#!/usr/bin/env python3
"""Burned-set TAPNext ablation with honest AMBIGUOUS proposal gaps."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    _candidate_local_score,
    _candidate_track_item,
    build_candidates,
    frozen_release_for_identity,
    wrist_track_from_x2,
)
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v2_tapnext_ablation import automatic_anchor, track_from_anchor
from scripts.run_p_eye_recovery_v3_ceiling_oracles import synthetic_gt_item

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
V2 = DATA / "P_EYE_RECOVERY_V2"
OUT = DATA / "P_EYE_RECOVERY_V3"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
FAILURES = {5, 7, 8, 11, 13, 14, 15, 16}
FALSE_TF = {5, 7, 8}
MATCH_RADIUS_DIAMETERS = 1.5  # Reuse the B2 oracle metric, not a V3-tuned value.


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def full_pool(x1: dict):
    return build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))


def trace_for(model, case: int, anchor, end: int) -> dict[int, dict]:
    trace_dir = OUT / "tapnext_gap_aware_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"CASE_{case:02d}_f{anchor[0]}_to_f{end}.json"
    old = next((V2 / "tapnext_additive_traces").glob(f"CASE_{case:02d}_f{anchor[0]}_to_*.json"), None)
    if path.is_file():
        raw = load(path)
    elif old is not None:
        raw = load(old)
        path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    else:
        raw = track_from_anchor(model, case, anchor, end)
        path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return {int(frame): value for frame, value in raw.items() if int(frame) <= end}


def ambiguous_point(frame: int, trace: dict, diameter: float, fps: float) -> dict:
    item = synthetic_gt_item(frame, trace["xy"], frame / fps, diameter, "tapnext_auto_anchor_indirect")
    item.update({
        "observation_type": "AMBIGUOUS",
        "observation_id": f"f{frame}:tapnext_ambiguous",
        "raw_confidence": 0.0,
        "detector_score": 0.0,
        "local_fusion_score": 0.0,
        "is_strong_anchor": False,
        "evidence": [{"source": "tapnext_auto_anchor", "role": "indirect_gap_geometry_not_direct_ball_evidence"}],
    })
    return item


def recoverable_visibility_blink(trace: dict[int, dict], frame: int, max_gap: int = 2) -> bool:
    """A short visibility blink may be bridged by direct candidate motion evidence."""
    return any((trace.get(future) or {}).get("visible") for future in range(frame + 1, frame + max_gap + 1))


def build_identity(x1: dict, x2: dict, pools: dict, anchor, trace: dict[int, dict]) -> tuple[dict, list[dict]]:
    config = PreReleaseRescueConfig()
    fusion_config = StateAwareFusionConfig()
    _, wrists = wrist_track_from_x2(x2)
    pose = int(anchor[2])
    fps = float(anchor[3])
    start = max(min(pools), pose - round(config.search_pre_seconds * fps))
    end = max(trace)
    chosen = {}
    detail = []
    baseline = {int(item["frame_index"]): item for item in x1.get("track") or []}
    summary = x2.get("summary") or {}
    last_contact = summary.get("last_likely_contact_frame")
    if not isinstance(last_contact, int) and isinstance(summary.get("strict_release_frame"), int):
        last_contact = int(summary["strict_release_frame"]) - 1

    # Direct hand relation supplies pre-anchor basketball evidence.
    for frame in range(start, anchor[0]):
        if isinstance(last_contact, int) and frame > last_contact:
            item = baseline.get(frame)
            history = [(i, chosen[i]) for i in sorted(chosen)[-2:]]
            if len(history) == 2 and history[-1][0] == frame - 1:
                (f0, p0), (f1, p1) = history
                elapsed = max(f1 - f0, 1)
                predicted = (p1['center_x_px'] + (p1['center_x_px'] - p0['center_x_px']) / elapsed,
                             p1['center_y_px'] + (p1['center_y_px'] - p0['center_y_px']) / elapsed)
                def continuity(option):
                    size = float(option.get('apparent_short_side_px') or 0)
                    ratio = size / max(float(p1.get('apparent_short_side_px') or 0), 1)
                    residual = math.hypot(option['center_x_px'] - predicted[0], option['center_y_px'] - predicted[1]) / max(size, 1)
                    return residual if .5 <= ratio <= 2 and residual <= fusion_config.predicted_motion_scale_short_sides else math.inf
                if item is None or not math.isfinite(continuity(item)):
                    alternatives = []
                    for candidate in pools.get(frame) or []:
                        if len(candidate.sources) < fusion_config.override_support_min_sources or candidate.raw_confidence < fusion_config.override_support_raw_confidence:
                            continue
                        proposed = _candidate_track_item(candidate)
                        residual = continuity(proposed)
                        if math.isfinite(residual):
                            alternatives.append((residual, proposed))
                    alternatives.sort(key=lambda option: option[0])
                    replacement = alternatives[0][1] if alternatives and (len(alternatives) == 1 or alternatives[1][0]-alternatives[0][0] >= fusion_config.ambiguity_margin) else None
                    if replacement is not None:
                        chosen[frame] = replacement
                        detail.append({'frame':frame,'status':'DIRECT_MOTION_REPAIRED_PRE_ANCHOR','candidate_id':replacement.get('observation_id')})
                        continue
            if item is not None and len(set(item.get("sources") or [])) >= 2:
                chosen[frame] = copy.deepcopy(item)
                detail.append({
                    "frame": frame,
                    "status": "PRESERVED_X1_POST_RELEASE_DIRECT",
                    "candidate_id": item.get("observation_id"),
                })
            continue
        wrist = wrists.get(frame)
        candidates = pools.get(frame) or []
        if wrist is None or not candidates:
            continue
        candidate = min(
            candidates,
            key=lambda item: math.hypot(item.center_x - wrist[0], item.center_y - wrist[1]) / max(item.short_side or 1.0, 1.0),
        )
        distance = math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / max(candidate.short_side or 1.0, 1.0)
        if distance <= config.alternative_near_distance_diameters:
            chosen[frame] = _candidate_track_item(candidate)
            detail.append({"frame": frame, "status": "DIRECT_HAND_SUPPORTED", "candidate_id": candidate.observation_id})

    chosen[anchor[0]] = _candidate_track_item(anchor[1])
    detail.append({"frame": anchor[0], "status": "STRONG_MULTI_EYE_HAND_ANCHOR", "candidate_id": anchor[1].observation_id})
    radius = MATCH_RADIUS_DIAMETERS * float(anchor[1].short_side or 1.0)
    for frame in range(anchor[0] + 1, end + 1):
        tap = trace.get(frame)
        tracker_visible = bool(tap and tap.get("visible"))
        if not tracker_visible and not recoverable_visibility_blink(trace, frame):
            detail.append({"frame": frame, "status": "OUT_OF_VIEW_OR_TRACKER_NOT_VISIBLE"})
            break
        options = []
        direct_history = [
            (prior, chosen[prior]) for prior in sorted(chosen)
            if prior < frame and chosen[prior].get("observation_type") != "AMBIGUOUS"
        ][-2:]
        predicted = None
        if len(direct_history) == 2:
            (f0, p0), (f1, p1) = direct_history
            elapsed = max(f1 - f0, 1)
            horizon = frame - f1
            predicted = (
                float(p1["center_x_px"]) + horizon * (float(p1["center_x_px"]) - float(p0["center_x_px"])) / elapsed,
                float(p1["center_y_px"]) + horizon * (float(p1["center_y_px"]) - float(p0["center_y_px"])) / elapsed,
            )
        for candidate in pools.get(frame) or []:
            tracker_distance = (math.hypot(candidate.center_x - tap["xy"][0], candidate.center_y - tap["xy"][1])
                                if tracker_visible else None)
            motion_distance = None if predicted is None else math.hypot(candidate.center_x - predicted[0], candidate.center_y - predicted[1])
            gate_radius = max(radius, MATCH_RADIUS_DIAMETERS * float(candidate.short_side or 1.0))
            strong_blink_override = (
                not tracker_visible
                and candidate.raw_confidence >= fusion_config.override_anchor_raw_confidence
                and candidate.detector_score >= fusion_config.override_anchor_detector_score
                and len(candidate.sources) >= fusion_config.override_anchor_min_sources
                and motion_distance is not None
                and motion_distance <= config.alternative_near_distance_diameters * max(float(candidate.short_side or 1.0), 1.0)
            )
            if ((tracker_distance is None or tracker_distance > gate_radius)
                    and (motion_distance is None or motion_distance > gate_radius)
                    and not strong_blink_override):
                continue
            tracker_agreement = (math.exp(-tracker_distance / max(2.0 * (candidate.short_side or 1.0), 1.0))
                                 if tracker_distance is not None else 0.0)
            motion_agreement = 0.0 if motion_distance is None else math.exp(-motion_distance / max(2.0 * (candidate.short_side or 1.0), 1.0))
            agreement = max(tracker_agreement, motion_agreement)
            evidence, _ = _candidate_local_score(candidate, config)
            previous_size = float(direct_history[-1][1].get("apparent_short_side_px") or 0) if direct_history else 0.0
            size_ratio = float(candidate.short_side or 0) / previous_size if previous_size > 0 else 1.0
            size_agreement = math.exp(-abs(math.log(max(size_ratio, 1e-6))) / fusion_config.size_log_scale)
            score = (
                config.detector_weight * evidence
                + config.temporal_weight * agreement
                + config.size_weight * size_agreement
            )
            distances = [value for value in (tracker_distance, motion_distance) if value is not None]
            options.append((score, agreement, -min(distances), candidate, tracker_agreement, motion_agreement, size_agreement))
        if not options:
            if tracker_visible:
                chosen[frame] = ambiguous_point(frame, tap, float(anchor[1].short_side or 1.0), fps)
                detail.append({"frame": frame, "status": "AMBIGUOUS_TRACKER_GAP", "xy": tap["xy"]})
            else:
                detail.append({"frame": frame, "status": "AMBIGUOUS_VISIBILITY_BLINK_NO_DIRECT_CANDIDATE"})
            continue
        score, agreement, negative_distance, candidate, tracker_agreement, motion_agreement, size_agreement = max(options, key=lambda row: row[:3])
        item = _candidate_track_item(candidate)
        if item["observation_type"] == "OBSERVED_SINGLE_EYE":
            item["observation_type"] = "OBSERVED_LOW_CONF_RESCUED"
            item["local_fusion_score"] = round(min(1.0, float(item["local_fusion_score"]) + config.temporal_weight * agreement), 6)
        item["evidence"].append({
            "source": "tapnext_auto_anchor",
            "role": ("additive_candidate_correspondence" if tracker_visible
                     else "visibility_blink_direct_motion_bridge"),
            "agreement": round(tracker_agreement, 6) if tracker_visible else None,
            "direct_motion_agreement": round(motion_agreement, 6),
        })
        chosen[frame] = item
        detail.append({
            "frame": frame,
            "status": ("DIRECT_CANDIDATE_MATCH" if tracker_visible
                       else "DIRECT_CANDIDATE_VISIBILITY_BLINK_BRIDGE"),
            "candidate_id": candidate.observation_id,
            "distance_px": round(-negative_distance, 4),
            "agreement": round(agreement, 6),
            "tracker_agreement": round(tracker_agreement, 6),
            "direct_motion_agreement": round(motion_agreement, 6),
            "size_agreement": round(size_agreement, 6),
            "combined_score": round(score, 6),
        })

    # Tracker-only centers stay AMBIGUOUS. Their scale comes from bracketing
    # direct detector observations instead of being frozen at the anchor size.
    direct_frames = sorted(
        frame for frame, item in chosen.items() if item["observation_type"] != "AMBIGUOUS"
    )
    for frame, item in chosen.items():
        if item["observation_type"] != "AMBIGUOUS":
            continue
        before = max((value for value in direct_frames if value < frame), default=None)
        after = min((value for value in direct_frames if value > frame), default=None)
        if before is not None and after is not None:
            weight = (frame - before) / (after - before)
            size = (
                (1.0 - weight) * float(chosen[before]["apparent_short_side_px"])
                + weight * float(chosen[after]["apparent_short_side_px"])
            )
            source = "bracketing_direct_candidate_size_interpolation"
        elif before is not None:
            size = float(chosen[before]["apparent_short_side_px"])
            source = "previous_direct_candidate_size"
        elif after is not None:
            size = float(chosen[after]["apparent_short_side_px"])
            source = "next_direct_candidate_size"
        else:
            continue
        item["apparent_short_side_px"] = round(size, 4)
        item["evidence"].append({"source": source, "role": "indirect_scale_only"})

    identity = copy.deepcopy(x1)
    identity["track"] = [chosen[frame] for frame in sorted(chosen)]
    identity["recovery_v3_gap_aware"] = {
        "production_eligible": False,
        "tracker_role": "additive candidate correspondence plus AMBIGUOUS gap geometry",
        "direct_evidence_rule": "Only detector candidates are direct; tracker-only gaps remain AMBIGUOUS",
        "detail": detail,
    }
    return identity, detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-stem", default="GAP_AWARE_TAPNEXT_ABLATION_V2")
    args = parser.parse_args()
    sys.path.insert(0, str(SOURCE))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    human_release = {
        index + 1: row["human_release_reference_frame"]
        for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])
    }
    post_gt = {row["case"]: row for row in load(V2 / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)
    rows = []
    baseline_release_total = 0
    baseline_available = 0
    for case in range(1, 26):
        directory = FIRST / f"CASE_{case:02d}"
        x1 = load(directory / "FIRST_PASS_X1.json")
        x2 = load(directory / "FIRST_PASS_X2_X2_2.json")
        baseline_frame = (x2.get("summary") or {}).get("strict_release_frame")
        baseline_ok = baseline_frame is not None and abs(int(baseline_frame) - human_release[case]) <= 2
        baseline_gate = tf_gate(x1, x2)
        baseline_release_total += baseline_ok
        baseline_available += baseline_gate["status"] == "AVAILABLE"
        if case not in FAILURES:
            rows.append({"case": case, "role": "CONTROL", "status": "PRESERVED_A2_BASELINE", "release_within_2": baseline_ok, "a2_gate": baseline_gate})
            continue

        pools = full_pool(x1)
        anchor = automatic_anchor(x1, x2, pools)
        if anchor is None:
            rows.append({"case": case, "role": "FAILURE", "status": "WITHHELD_NO_STRONG_DIRECT_ANCHOR", "release_within_2": False,
                         "a2_gate": {"status": "WITHHELD", "reason": "no_strong_direct_hand_ball_anchor"}, "identity_repaired": False})
            continue
        end = min(max(pools), int(anchor[2]) + round(PreReleaseRescueConfig().search_post_seconds * float(anchor[3])))
        trace = trace_for(model, case, anchor, end)
        identity, detail = build_identity(x1, x2, pools, anchor, trace)
        release, attempt = frozen_release_for_identity(identity, x2)
        strict = (release.get("summary") or {}).get("strict_release_frame")
        selected = {int(item["frame_index"]): item.get("observation_id") for item in identity["track"]}
        candidate_labels = [item for item in post_gt[case]["frames"] if item.get("matched_candidate_id")]
        hits = sum(selected.get(int(item["frame"])) == item["matched_candidate_id"] for item in candidate_labels)
        repaired = bool(candidate_labels) and hits == len(candidate_labels)
        rows.append({
            "case": case,
            "role": "FAILURE",
            "status": "COMPLETED",
            "anchor": {"frame": anchor[0], "candidate_id": anchor[1].observation_id},
            "identity_repaired": repaired,
            "post_release_candidate_hits": hits,
            "post_release_candidate_denominator": len(candidate_labels),
            "strict_release_frame": strict,
            "release_within_2": strict is not None and abs(int(strict) - human_release[case]) <= 2,
            "a2_gate": tf_gate(identity, release),
            "valid_release_epoch": bool(attempt.get("valid_epoch")),
            "ambiguous_gap_frames": [item["frame"] for item in detail if item["status"] == "AMBIGUOUS_TRACKER_GAP"],
            "selection_detail": detail,
        })

    by_case = {row["case"]: row for row in rows}
    failure_baseline_success = sum(
        (load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X2_X2_2.json").get("summary") or {}).get("strict_release_frame") is not None
        and abs(int((load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X2_X2_2.json").get("summary") or {})["strict_release_frame"]) - human_release[case]) <= 2
        for case in FAILURES
    )
    release_total = baseline_release_total - failure_baseline_success + sum(by_case[case]["release_within_2"] for case in FAILURES)
    repaired_count = sum(by_case[case].get("identity_repaired", False) for case in FAILURES)
    available_total = sum(row["a2_gate"]["status"] == "AVAILABLE" for row in rows)
    false_tf = sum(by_case[case]["a2_gate"]["status"] == "AVAILABLE" and not by_case[case]["identity_repaired"] for case in FALSE_TF)
    aggregates = {
        "identity": f"{17 + repaired_count}/25",
        "identity_definition": "burned CLEAN25 case-level release-window identity; controls retain frozen A2 result and failures require all independently labeled detector-candidate frames from release through +5 to match",
        "identity_repaired_failures": f"{repaired_count}/8",
        "release_within_2": f"{release_total}/25",
        "false_trustedflight_05_07_08": f"{false_tf}/3",
        "trustedflight_available": f"{available_total}/25",
        "withheld": f"{25 - available_total}/25",
        "control_changes": 0,
        "baseline_reference": {"release_within_2": f"{baseline_release_total}/25", "trustedflight_available": f"{baseline_available}/25"},
    }
    payload = {
        "schema_version": "P_EYE_RECOVERY_V3_GAP_AWARE_TAPNEXT_ABLATION_V2",
        "supersedes": "V1, which kept tracker-gap diameter fixed at the anchor size.",
        "scope": "Burned CLEAN25 only; no production changes; post-release GT used for scoring only.",
        "method": {
            "anchor": "automatic existing strong multi-eye hand-supported candidate",
            "candidate_match": "existing clustered candidate within 1.5 anchor diameters; detector evidence plus TAPNext agreement",
            "gap": "tracker-only position is AMBIGUOUS with zero direct-ball confidence",
            "gap_size": "offline interpolation from bracketing direct candidate sizes",
            "single_eye": "existing candidate may become OBSERVED_LOW_CONF_RESCUED when correspondence-supported",
            "trust": "A2 remains final authority",
        },
        "metric_caveat": "Identity is a burned-set release-window score, not fresh held-out whole-clip identity generalization.",
        "aggregates": aggregates,
        "cases": rows,
    }
    (OUT / f"{args.artifact_stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P-EYE Recovery V3 gap-aware TAPNext ablation", "",
        "V2 keeps tracker-only gaps AMBIGUOUS and interpolates only their apparent size from bracketing direct candidates.", "",
        "Burned CLEAN25 only. Tracker-only gaps are AMBIGUOUS, never direct basketball observations. A2 retains final authority.", "",
        "| Metric | Frozen A2 | Gap-aware TAPNext |", "|---|---:|---:|",
        f"| Release-window identity (burned GT) | 17/25 | {aggregates['identity']} |",
        f"| Release ±2 | {baseline_release_total}/25 | {aggregates['release_within_2']} |",
        f"| False TF 05/07/08 | 0/3 | {aggregates['false_trustedflight_05_07_08']} |",
        f"| TF available | {baseline_available}/25 | {aggregates['trustedflight_available']} |",
        "", "Identity here is case-level release-window scoring on burned CLEAN25, not a fresh held-out whole-clip claim.",
        "", "## Failures", "", "| Case | Anchor | Candidate hits | Identity repaired | Strict release | ±2 | A2 | Ambiguous gaps |", "|---|---|---:|---|---:|---|---|---|",
    ]
    for case in sorted(FAILURES):
        row = by_case[case]
        anchor = row.get("anchor") or {}
        lines.append(f"| {case:02d} | {anchor.get('frame')}:{anchor.get('candidate_id')} | {row.get('post_release_candidate_hits', 0)}/{row.get('post_release_candidate_denominator', 0)} | {row.get('identity_repaired', False)} | {row.get('strict_release_frame')} | {row['release_within_2']} | {row['a2_gate']['status']} | {row.get('ambiguous_gap_frames', [])} |")
    (OUT / f"{args.artifact_stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(aggregates, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
