#!/usr/bin/env python3
"""Burned CLEAN25 ablation: frozen X1/A2 vs TAPNext++ additive evidence.

TAPNext++ never emits an observation and never supplies a fallback point.  It
only adds a correspondence term while existing X1 candidates are reranked.
Static conflict is a negative trigger/evidence term A2 remains the final trust gate.
"""
from __future__ import annotations

import json
import math
import sys
import copy
from dataclasses import replace
from math import exp
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    _Path,
    _candidate_local_score,
    _distance_diameters,
    _interaction_run_start,
    build_candidates,
    frozen_release_for_identity,
    rescued_identity,
    static_locus_risk,
    wrist_track_from_x2,
)
from backend.p_eye_state_aware_fusion import (
    ShotState, StateAwareFusionConfig, _Hypothesis, _hard_reachable,
    _motion_score, _separation_score, _size_score,
)
from scripts.run_p_eye_recovery_sprint_v1 import static_suspect, tf_gate

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
OUT = DATA / "P_EYE_RECOVERY_V2"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
FAILURES = {5, 7, 8, 11, 13, 14, 15, 16}
FALSE_TF = {5, 7, 8}
CONTROLS = {1, 2, 3, 4, 6, 9, 10, 12, 17, 18, 19, 20, 21, 22, 23, 24, 25}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(payload):
    return {int(row["frame_index"]): row.get("observation_id") for row in payload.get("track") or []}


def automatic_anchor(x1, x2, pools):
    human_ball = x2.get("human_ball_release") or {}
    pose = (human_ball.get("release_pose") or {}).get("pose_only_frame") or (x2.get("summary") or {}).get("pose_only_release_frame")
    if pose is None:
        return None
    pose = int(pose)
    fps = float(human_ball.get("fps") or 30.0)
    _, wrists = wrist_track_from_x2(x2)
    options = []
    for frame in range(pose - round(0.3 * fps), pose + 1):
        if frame not in pools or frame not in wrists:
            continue
        wrist = wrists[frame]
        for candidate in pools[frame]:
            hand_distance = math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / max(candidate.short_side or 1.0, 1.0)
            # Reuse the frozen rescue's direct-candidate radius and X2.3's
            # existing strong-anchor definition; no Recovery V2 threshold.
            strong = (candidate.raw_confidence >= 0.50 and candidate.detector_score >= 0.75
                      and len(candidate.sources) >= 2)
            if strong and hand_distance <= PreReleaseRescueConfig().alternative_near_distance_diameters:
                options.append((frame, candidate.raw_confidence, -hand_distance, candidate))
    if not options:
        return None
    frame, _, _, candidate = max(options, key=lambda item: (item[0], item[1], item[2]))
    return frame, candidate, pose, fps


def track_from_anchor(model, case, anchor, end):
    frame0, candidate, _, _ = anchor
    state = None
    result = {}
    for frame in range(frame0, end + 1):
        image = cv2.imread(str(FIRST / f"CASE_{case:02d}" / "frames" / f"frame_{frame:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(frame)
        query = np.asarray([[candidate.center_x, candidate.center_y]], dtype=np.float32) if state is None else None
        points, visible, state = model.track_frame(image, query, state)
        result[frame] = {"xy": points[0].astype(float).tolist(), "visible": bool(visible[0])}
    return result


def tap_agreement(path, trace):
    values = []
    detail = []
    for candidate in path.candidates:
        item = trace.get(candidate.frame_index)
        if not item or not item["visible"]:
            continue
        distance = math.hypot(candidate.center_x - item["xy"][0], candidate.center_y - item["xy"][1])
        score = math.exp(-distance / max(2.0 * (candidate.short_side or 1.0), 1.0))
        values.append(score)
        detail.append({"frame": candidate.frame_index, "candidate_id": candidate.observation_id,
                       "distance_px": round(distance, 4), "agreement": round(score, 6)})
    return (sum(values) / len(values) if values else 0.0), detail


def candidate_tap_agreement(candidate, trace):
    item = trace.get(candidate.frame_index)
    if not item or not item["visible"]:
        return 0.0
    distance = math.hypot(candidate.center_x - item["xy"][0], candidate.center_y - item["xy"][1])
    return math.exp(-distance / max(2.0 * (candidate.short_side or 1.0), 1.0))


def search_with_tap(x1, x2, pools, trace, anchor, config):
    """The frozen A3 beam with one additive term moved before beam pruning."""
    side, wrists = wrist_track_from_x2(x2)
    if side is None or not wrists:
        return []
    human_ball = x2.get("human_ball_release") or {}
    fps = float(human_ball.get("fps") or 30.0)
    pose_frame = int((human_ball.get("release_pose") or {}).get("pose_only_frame") or (x2.get("summary") or {}).get("pose_only_release_frame"))
    interaction_start = _interaction_run_start(pools, wrists, pose_frame, fps, config)
    context_start = (interaction_start if interaction_start is not None else pose_frame - round(config.search_pre_seconds * fps)) - round(config.interaction_context_seconds * fps)
    # A correspondence chain is meaningful only after its direct-evidence
    # anchor.  Earlier arbitrary hypotheses must not inherit its support.
    start = max(min(pools), context_start, pose_frame - round(config.release_seed_pre_seconds * fps), anchor[0])
    end = min(max(pools), pose_frame + round(config.search_post_seconds * fps))
    frames = [frame for frame in range(start, end + 1) if frame in pools and frame in wrists]
    beam = []
    state_config = StateAwareFusionConfig()
    for frame in frames:
        next_beam = []
        frame_candidates = [anchor[1]] if frame == anchor[0] else pools[frame]
        for candidate in frame_candidates:
            wrist = wrists[frame]
            proximity = exp(-_distance_diameters(candidate, wrist) / config.hand_distance_scale_diameters)
            evidence, multi_eye = _candidate_local_score(candidate, config)
            for parent in beam or [None]:
                previous = parent.hypothesis.last_observation if parent else None
                if previous is not None and not _hard_reachable(previous, candidate, state_config):
                    continue
                hypothesis = copy.copy(parent.hypothesis) if parent else _Hypothesis(score=0.0, path=[])
                hypothesis.path = [*(parent.hypothesis.path if parent else []), candidate]
                temporal = _motion_score(hypothesis, candidate, state_config, ShotState.HAND_COUPLED) if parent else 0.55
                size = _size_score(previous, candidate, state_config)
                separation = _separation_score(hypothesis, candidate, wrist, state_config) if parent else None
                interaction = proximity if frame < pose_frame - 1 else max(0.25 * proximity, float(separation or 0.0))
                tap = candidate_tap_agreement(candidate, trace)
                increment = (config.interaction_weight * interaction + config.temporal_weight * temporal
                             + config.size_weight * size + config.detector_weight * evidence
                             + config.temporal_weight * tap)
                hypothesis.score = (parent.hypothesis.score if parent else 0.0) + increment
                hypothesis.previous_observation = previous
                hypothesis.last_observation = candidate
                hypothesis.previous_wrist = parent.hypothesis.last_wrist if parent else None
                hypothesis.last_wrist = wrist
                next_beam.append(_Path(
                    score=(parent.score if parent else 0.0) + increment,
                    candidates=hypothesis.path, hypothesis=hypothesis,
                    interaction_sum=(parent.interaction_sum if parent else 0.0) + interaction,
                    temporal_sum=(parent.temporal_sum if parent else 0.0) + temporal,
                    multi_eye_sum=(parent.multi_eye_sum if parent else 0.0) + multi_eye,
                    appearance_sum=0.0,
                ))
        next_beam.sort(key=lambda item: item.score, reverse=True)
        beam = next_beam[:config.beam_width]
        if not beam:
            return []
    for path in beam:
        path.score -= static_locus_risk(path.candidates, wrists, config)
    beam.sort(key=lambda item: item.score, reverse=True)
    return beam[:config.output_hypotheses]


def main() -> None:
    sys.path.insert(0, str(SOURCE))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    human_release = {
        index + 1: row["human_release_reference_frame"]
        for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])
    }
    gt = {item["case"]: item for item in load(OUT / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)
    trace_dir = OUT / "tapnext_additive_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    configs = PreReleaseRescueConfig()
    search_config = replace(configs, beam_width=256, output_hypotheses=96)
    for case in range(1, 26):
        case_dir = FIRST / f"CASE_{case:02d}"
        x1 = load(case_dir / "FIRST_PASS_X1.json")
        x2 = load(case_dir / "FIRST_PASS_X2_X2_2.json")
        suspect, static_evidence = static_suspect(x1, x2)
        baseline_release = (x2.get("summary") or {}).get("strict_release_frame")
        baseline_gate = tf_gate(x1, x2)
        row = {
            "case": case, "role": "FAILURE" if case in FAILURES else "CONTROL",
            "static_conflict_trigger": suspect, "static_conflict_evidence": static_evidence if suspect else None,
            "baseline": {"release_frame": baseline_release,
                         "release_within_2": baseline_release is not None and abs(int(baseline_release) - human_release[case]) <= 2,
                         "a2_gate": baseline_gate, "selected": selected(x1)},
            "tapnext": {"status": "PRESERVED_X1_NO_STATIC_CONFLICT"},
        }
        if not suspect:
            row["tapnext"].update({"release_frame": baseline_release, "release_within_2": row["baseline"]["release_within_2"],
                                   "a2_gate": baseline_gate, "selected": row["baseline"]["selected"], "changed_frames": 0})
            rows.append(row)
            continue

        pools = build_candidates(x1)
        anchor = automatic_anchor(x1, x2, pools)
        if anchor is None:
            row["tapnext"] = {"status": "WITHHELD_NO_DIRECT_HAND_BALL_ANCHOR", "release_frame": None,
                              "release_within_2": False, "a2_gate": {"status": "WITHHELD", "reason": "no_direct_hand_ball_anchor"},
                              "selected": row["baseline"]["selected"], "changed_frames": 0}
            rows.append(row)
            continue
        anchor_frame, anchor_candidate, pose_frame, fps = anchor
        end = min(max(pools), pose_frame + round(configs.search_post_seconds * fps))
        trace_path = trace_dir / f"CASE_{case:02d}_f{anchor_frame}_to_f{end}.json"
        if trace_path.is_file():
            trace = {int(frame): value for frame, value in load(trace_path).items()}
            print(f"CASE {case:02d}: cached auto-anchor trace", flush=True)
        else:
            print(f"CASE {case:02d}: auto anchor {anchor_frame}:{anchor_candidate.observation_id} -> {end}", flush=True)
            trace = track_from_anchor(model, case, anchor, end)
            trace_path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
        paths = search_with_tap(x1, x2, pools, trace, anchor, search_config)
        rescored = []
        for path in paths:
            agreement, detail = tap_agreement(path, trace)
            # The correspondence term is already included before beam pruning.
            combined = path.score
            rescored.append((combined, path.score, agreement, path, detail))
        rescored.sort(key=lambda item: item[0], reverse=True)
        if not rescored:
            row["tapnext"] = {"status": "WITHHELD_NO_CANDIDATE_PATH", "release_frame": None,
                              "release_within_2": False, "a2_gate": {"status": "WITHHELD", "reason": "no_candidate_path"},
                              "selected": row["baseline"]["selected"], "changed_frames": 0}
            rows.append(row)
            continue
        combined, base_score, agreement, path, detail = rescored[0]
        _, wrists = wrist_track_from_x2(x2)
        identity = rescued_identity(x1, path, wrists, "static_conflict_plus_direct_hand_ball_anchor",
                                    static_evidence, "TAPNEXT_ADDITIVE", len(paths), configs)
        release, _ = frozen_release_for_identity(identity, x2)
        gate = tf_gate(identity, release)
        release_frame = (release.get("summary") or {}).get("strict_release_frame")
        row["tapnext"] = {
            "status": "COMPLETED", "anchor": {"frame": anchor_frame, "candidate_id": anchor_candidate.observation_id,
                                                "xy": [anchor_candidate.center_x, anchor_candidate.center_y],
                                                "provenance": "latest_existing_strong_multi_eye_hand_supported_candidate_at_or_before_pose"},
            "tracker_role": "additive_candidate_correspondence_only_no_point_fallback",
            "base_path_score": round(base_score, 6), "mean_tap_agreement": round(agreement, 6),
            "combined_rescore": round(combined, 6), "selected_path_tap_detail": detail,
            "release_frame": release_frame,
            "release_within_2": release_frame is not None and abs(int(release_frame) - human_release[case]) <= 2,
            "a2_gate": gate, "selected": selected(identity),
            "changed_frames": len((identity.get("x2_3_identity_rescue") or {}).get("rescued_frames") or []),
        }
        rows.append(row)

    # Independent post-release scoring is diagnostic only; it never participates in selection.
    for row in rows:
        if row["case"] not in gt:
            continue
        labels = gt[row["case"]]["frames"]
        for variant in ("baseline", "tapnext"):
            picks = row[variant]["selected"]
            candidate_labels = [item for item in labels if item["matched_candidate_id"]]
            hits = sum(picks.get(str(item["frame"]), picks.get(item["frame"])) == item["matched_candidate_id"] for item in candidate_labels)
            row[variant]["post_release_candidate_hits"] = hits
            row[variant]["post_release_candidate_denominator"] = len(candidate_labels)

    def aggregate(variant):
        return {
            "identity": 17 + sum(
                row[variant].get("post_release_candidate_hits", 0) == row[variant].get("post_release_candidate_denominator", -1)
                and row[variant].get("post_release_candidate_denominator", 0) > 0
                for row in rows if row["case"] in FAILURES
            ),
            "release_within_2": sum(bool(row[variant]["release_within_2"]) for row in rows),
            "false_trustedflight_05_07_08": sum(row[variant]["a2_gate"]["status"] == "AVAILABLE" for row in rows if row["case"] in FALSE_TF),
            "trustedflight_available": sum(row[variant]["a2_gate"]["status"] == "AVAILABLE" for row in rows),
            "withheld_or_abstained": sum(row[variant]["a2_gate"]["status"] != "AVAILABLE" for row in rows),
            "control_identity_changes": sum(row["tapnext"].get("changed_frames", 0) > 0 for row in rows if row["case"] in CONTROLS) if variant == "tapnext" else 0,
        }

    payload = {
        "schema_version": "P_EYE_RECOVERY_V2_TAPNEXT_ADDITIVE_ABLATION_V1",
        "scope": "Burned CLEAN25 only; no fresh exam; frozen first-pass artifacts read-only.",
        "method": {
            "trigger": "state-aware static conflict negative evidence",
            "anchor": "pose-0.2s nearest normalized shooting-wrist X1 candidate",
            "tapnext": "additive correspondence term at existing temporal weight; candidate pool only; no tracker-point fallback",
            "trust": "A2 evidence-sufficiency gate remains final authority",
            "gt_usage": "post-release GT used after inference for scoring only",
        },
        "aggregates": {"X1_A2_BASELINE": aggregate("baseline"), "X1_TAPNEXT_ADDITIVE_A2": aggregate("tapnext")},
        "cases": rows,
    }
    (OUT / "TAPNEXTPP_ADDITIVE_ABLATION_V1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["aggregates"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
