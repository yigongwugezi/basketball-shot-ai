from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from math import exp, hypot
from statistics import median
from typing import Any

from backend.basketball_eye_fusion import FusionConfig, _cosine
from backend.p_eye_release_bridge import _decode_release_attempt, release_epoch_from_human_ball, select_trusted_flight_candidate
from backend.p_eye_state_aware_fusion import (
    Candidate,
    ShotState,
    StateAwareFusionConfig,
    _Hypothesis,
    _base_score,
    _hard_reachable,
    _motion_score,
    _separation_score,
    _size_score,
    build_candidates,
)

CONTRACT_VERSION = "P-EYE-X2.3-PRE-RELEASE-IDENTITY-RESCUE-V0"


@dataclass(frozen=True, slots=True)
class PreReleaseRescueConfig:
    beam_width: int = 96
    output_hypotheses: int = 24
    search_pre_seconds: float = 1.0
    search_post_seconds: float = 1.2
    interaction_context_seconds: float = 0.2
    release_seed_pre_seconds: float = 0.3
    trigger_max_contact_coverage: float = 0.05
    trigger_min_x1_coverage: float = 0.70
    trigger_far_distance_diameters: float = 4.0
    trigger_far_fraction: float = 0.75
    alternative_near_distance_diameters: float = 2.5
    alternative_min_consecutive_frames: int = 3
    hand_distance_scale_diameters: float = 2.5
    detector_weight: float = 0.16
    interaction_weight: float = 0.46
    temporal_weight: float = 0.28
    size_weight: float = 0.08
    appearance_weight: float = 0.02
    static_locus_radius_diameters: float = 1.0


@dataclass(slots=True)
class _Path:
    score: float
    candidates: list[Candidate]
    hypothesis: _Hypothesis
    interaction_sum: float = 0.0
    temporal_sum: float = 0.0
    multi_eye_sum: float = 0.0
    appearance_sum: float = 0.0


def _selected_side(x2_payload: dict[str, Any]) -> str | None:
    release = x2_payload.get("human_ball_release") or {}
    search = release.get("release_search") or {}
    side = search.get("selected_side") or search.get("pose_preferred_side") or (release.get("release_pose") or {}).get("shooting_side")
    return str(side) if side in {"left", "right"} else None


def wrist_track_from_x2(x2_payload: dict[str, Any]) -> tuple[str | None, dict[int, tuple[float, float]]]:
    side = _selected_side(x2_payload)
    sequence = ((x2_payload.get("human_ball_release") or {}).get("contact_state_sequence") or [])
    wrist = {
        int(item["frame"]): (float(item["wrist"][0]), float(item["wrist"][1]))
        for item in sequence
        if isinstance(item.get("wrist"), (list, tuple)) and len(item["wrist"]) == 2
    }
    return side, wrist


def _distance_diameters(candidate: Candidate, wrist: tuple[float, float]) -> float:
    return hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / max(candidate.short_side or 1.0, 1.0)


def _x1_distances(x1_payload: dict[str, Any], wrists: dict[int, tuple[float, float]]) -> list[float]:
    output = []
    for item in x1_payload.get("track") or []:
        frame = int(item["frame_index"])
        wrist = wrists.get(frame)
        if wrist is None or item.get("center_x_px") is None or item.get("apparent_short_side_px") is None:
            continue
        output.append(hypot(float(item["center_x_px"]) - wrist[0], float(item["center_y_px"]) - wrist[1]) / max(float(item["apparent_short_side_px"]), 1.0))
    return output


def _alternative_close_run(pools: dict[int, list[Candidate]], wrists: dict[int, tuple[float, float]], config: PreReleaseRescueConfig) -> int:
    longest = current = 0
    for frame in sorted(wrists):
        close = any(not candidate.is_x1_selected and _distance_diameters(candidate, wrists[frame]) <= config.alternative_near_distance_diameters for candidate in pools.get(frame, []))
        current = current + 1 if close else 0
        longest = max(longest, current)
    return longest


def _interaction_run_start(pools: dict[int, list[Candidate]], wrists: dict[int, tuple[float, float]], pose_frame: int, fps: float, config: PreReleaseRescueConfig) -> int | None:
    runs: list[list[int]] = []
    current: list[int] = []
    for frame in sorted(frame for frame in wrists if frame <= pose_frame):
        close = any(not candidate.is_x1_selected and _distance_diameters(candidate, wrists[frame]) <= config.alternative_near_distance_diameters for candidate in pools.get(frame, []))
        if close and (not current or frame == current[-1] + 1):
            current.append(frame)
        else:
            if len(current) >= config.alternative_min_consecutive_frames:
                runs.append(current)
            current = [frame] if close else []
    if len(current) >= config.alternative_min_consecutive_frames:
        runs.append(current)
    eligible = [run for run in runs if pose_frame - run[-1] <= round(config.search_pre_seconds * fps)]
    return max(eligible, key=lambda run: (run[-1], len(run)))[0] if eligible else None


def rescue_trigger(x1_payload: dict[str, Any], x2_payload: dict[str, Any], pools: dict[int, list[Candidate]], config: PreReleaseRescueConfig = PreReleaseRescueConfig()) -> tuple[bool, str, dict[str, Any]]:
    human_ball = x2_payload.get("human_ball_release") or {}
    strict = human_ball.get("strict_release") or {}
    if strict.get("frame") is not None or strict.get("status") == "ok":
        return False, "baseline_strict_release_available", {}
    side, wrists = wrist_track_from_x2(x2_payload)
    if side is None or not wrists:
        return False, "pose_wrist_unavailable", {}
    coverage = float((x1_payload.get("summary") or {}).get("selected_observed_frames", 0)) / max(len(x1_payload.get("track") or []), 1)
    if coverage < config.trigger_min_x1_coverage:
        return False, "x1_track_coverage_insufficient", {"x1_coverage": coverage}
    contact_coverage = float(human_ball.get("contact_state_coverage") or 0.0)
    if contact_coverage > config.trigger_max_contact_coverage or (human_ball.get("supporting_evidence") or {}).get("last_likely_contact_frame") is not None:
        return False, "baseline_has_human_ball_interaction", {"contact_state_coverage": contact_coverage}
    distances = _x1_distances(x1_payload, wrists)
    far_fraction = sum(value >= config.trigger_far_distance_diameters for value in distances) / max(len(distances), 1)
    if not distances or far_fraction < config.trigger_far_fraction:
        return False, "x1_not_persistently_detached_from_wrist", {"far_fraction": far_fraction}
    close_run = _alternative_close_run(pools, wrists, config)
    if close_run < config.alternative_min_consecutive_frames:
        return False, "no_multiframe_human_ball_alternative", {"longest_close_run": close_run}
    return True, "frozen_decoder_abstained_with_persistently_detached_x1_and_multiframe_alternative", {
        "selected_side": side,
        "x1_coverage": round(coverage, 6),
        "contact_state_coverage": contact_coverage,
        "x1_far_fraction": round(far_fraction, 6),
        "x1_median_wrist_distance_diameters": round(median(distances), 6),
        "alternative_close_run_frames": close_run,
    }


def static_locus_risk(candidates: list[Candidate], wrists: dict[int, tuple[float, float]], config: PreReleaseRescueConfig = PreReleaseRescueConfig()) -> float:
    if len(candidates) < 2:
        return 0.0
    scale = max(median([candidate.short_side or 1.0 for candidate in candidates]), 1.0)
    first = candidates[0]
    span = max(hypot(candidate.center_x - first.center_x, candidate.center_y - first.center_y) for candidate in candidates) / scale
    staticness = exp(-span / max(config.static_locus_radius_diameters, 1e-6))
    proximity = [exp(-_distance_diameters(candidate, wrists[candidate.frame_index]) / config.hand_distance_scale_diameters) for candidate in candidates if candidate.frame_index in wrists]
    interaction_disconnect = 1.0 - max(proximity, default=0.0)
    return float(staticness * interaction_disconnect)


def _candidate_local_score(candidate: Candidate, config: PreReleaseRescueConfig) -> tuple[float, float]:
    state_config = StateAwareFusionConfig()
    evidence = _base_score(candidate, state_config)
    multi_eye = 1.0 - exp(-max(0, len(candidate.sources) - 1))
    return evidence, multi_eye


def search_hypotheses(x1_payload: dict[str, Any], x2_payload: dict[str, Any], pools: dict[int, list[Candidate]], ablation: str, appearance_by_id: dict[str, tuple[float, ...]] | None = None, config: PreReleaseRescueConfig = PreReleaseRescueConfig()) -> list[_Path]:
    if ablation not in {"A1", "A2", "A3"}:
        raise ValueError(f"Unknown ablation: {ablation}")
    side, wrists = wrist_track_from_x2(x2_payload)
    if side is None or not wrists:
        return []
    fps = float((x2_payload.get("human_ball_release") or {}).get("fps") or 30.0)
    pose_frame = int(((x2_payload.get("human_ball_release") or {}).get("release_pose") or {}).get("pose_only_frame") or (x2_payload.get("summary") or {}).get("pose_only_release_frame"))
    interaction_start = _interaction_run_start(pools, wrists, pose_frame, fps, config)
    interaction_context_start = (interaction_start if interaction_start is not None else pose_frame - round(config.search_pre_seconds * fps)) - round(config.interaction_context_seconds * fps)
    start = max(min(pools), interaction_context_start, pose_frame - round(config.release_seed_pre_seconds * fps))
    end = min(max(pools), pose_frame + round(config.search_post_seconds * fps))
    frames = [frame for frame in range(start, end + 1) if frame in pools and frame in wrists]
    beam: list[_Path] = []
    state_config = StateAwareFusionConfig()
    appearances = appearance_by_id or {}
    for frame in frames:
        next_beam: list[_Path] = []
        for candidate in pools[frame]:
            wrist = wrists[frame]
            proximity = exp(-_distance_diameters(candidate, wrist) / config.hand_distance_scale_diameters)
            evidence, multi_eye = _candidate_local_score(candidate, config)
            parents = beam or [None]
            for parent in parents:
                previous = parent.hypothesis.last_observation if parent else None
                if previous is not None and not _hard_reachable(previous, candidate, state_config):
                    continue
                hypothesis = copy.copy(parent.hypothesis) if parent else _Hypothesis(score=0.0, path=[])
                hypothesis.path = [*(parent.hypothesis.path if parent else []), candidate]
                temporal = _motion_score(hypothesis, candidate, state_config, ShotState.HAND_COUPLED) if parent else 0.55
                size = _size_score(previous, candidate, state_config)
                separation = _separation_score(hypothesis, candidate, wrist, state_config) if parent else None
                interaction = proximity if frame < pose_frame - 1 else max(0.25 * proximity, float(separation or 0.0))
                appearance = _cosine(appearances.get(previous.observation_id) if previous else None, appearances.get(candidate.observation_id))
                if ablation == "A1":
                    increment = 0.75 * interaction + 0.15 * evidence + 0.10 * multi_eye
                else:
                    increment = config.interaction_weight * interaction + config.temporal_weight * temporal + config.size_weight * size + config.detector_weight * evidence + config.appearance_weight * appearance
                hypothesis.score = (parent.hypothesis.score if parent else 0.0) + increment
                hypothesis.previous_observation = previous
                hypothesis.last_observation = candidate
                hypothesis.previous_wrist = parent.hypothesis.last_wrist if parent else None
                hypothesis.last_wrist = wrist
                next_beam.append(_Path(
                    score=(parent.score if parent else 0.0) + increment,
                    candidates=hypothesis.path,
                    hypothesis=hypothesis,
                    interaction_sum=(parent.interaction_sum if parent else 0.0) + interaction,
                    temporal_sum=(parent.temporal_sum if parent else 0.0) + temporal,
                    multi_eye_sum=(parent.multi_eye_sum if parent else 0.0) + multi_eye,
                    appearance_sum=(parent.appearance_sum if parent else 0.0) + appearance,
                ))
        next_beam.sort(key=lambda item: item.score, reverse=True)
        beam = next_beam[: config.beam_width]
        if not beam:
            return []
    # A1 is deliberately a soft, state-aware veto: it does not delete slow
    # HAND_CONTROLLED observations.  It only discounts a whole alternative
    # path when that path stays at one image locus while its wrist evidence is
    # disconnected.  A3 combines that selection veto with the later survival
    # gate in the recovery runner.
    if ablation in {"A1", "A3"}:
        for path in beam:
            path.score -= static_locus_risk(path.candidates, wrists, config)
        beam.sort(key=lambda item: item.score, reverse=True)
    return beam[: config.output_hypotheses]


def _candidate_track_item(candidate: Candidate) -> dict[str, Any]:
    bidirectional = (candidate.forward_support + candidate.backward_support) / 2.0
    local = 0.35 * candidate.detector_score + 0.25 * bidirectional + (0.08 if len(candidate.sources) > 1 else 0.0)
    strong = candidate.raw_confidence >= 0.50 and candidate.detector_score >= 0.75 and len(candidate.sources) >= 2
    return {
        "frame_index": candidate.frame_index,
        "timestamp": candidate.timestamp,
        "observation_type": "OBSERVED_MULTI_EYE" if len(candidate.sources) > 1 else "OBSERVED_SINGLE_EYE",
        "observation_id": candidate.observation_id,
        "center_x_px": round(candidate.center_x, 4),
        "center_y_px": round(candidate.center_y, 4),
        "bbox_xyxy": None,
        "apparent_short_side_px": round(float(candidate.short_side), 4) if candidate.short_side is not None else None,
        "raw_confidence": round(candidate.raw_confidence, 6),
        "detector_score": round(candidate.detector_score, 6),
        "sources": list(candidate.sources),
        "is_strong_anchor": strong,
        "forward_support": round(candidate.forward_support, 6),
        "backward_support": round(candidate.backward_support, 6),
        "local_fusion_score": round(local, 6),
        "path_conditioned_score": None,
        "evidence": [{"source": source, "provenance": "x1_clustered_candidate"} for source in candidate.sources],
        "x2_3_provenance": {"direct": True, "interpolated": False, "source": "x1_frame_level_clustered_candidate"},
    }


def rescued_identity(x1_payload: dict[str, Any], path: _Path, wrists: dict[int, tuple[float, float]], trigger_reason: str, trigger_evidence: dict[str, Any], ablation: str, hypothesis_count: int, config: PreReleaseRescueConfig = PreReleaseRescueConfig()) -> dict[str, Any]:
    output = copy.deepcopy(x1_payload)
    original = {int(item["frame_index"]): item for item in x1_payload.get("track") or []}
    chosen = {candidate.frame_index: candidate for candidate in path.candidates}
    records, track = [], []
    for frame in sorted(original):
        candidate = chosen.get(frame)
        old = original[frame]
        if candidate is None or candidate.observation_id == old.get("observation_id"):
            track.append(copy.deepcopy(old))
            continue
        new = _candidate_track_item(candidate)
        track.append(new)
        wrist = wrists.get(frame)
        previous = path.candidates[max(0, path.candidates.index(candidate) - 1)]
        relative_motion = hypot(candidate.center_x - previous.center_x, candidate.center_y - previous.center_y) / max(candidate.short_side or previous.short_side or 1.0, 1.0)
        records.append({
            "frame_index": frame,
            "original_x1_observation_id": old.get("observation_id"),
            "new_observation_id": candidate.observation_id,
            "source_detectors": list(candidate.sources),
            "observation_provenance": "DIRECT_X1_CLUSTERED_CANDIDATE",
            "interpolated": False,
            "wrist_distance_diameters": round(_distance_diameters(candidate, wrist), 6) if wrist else None,
            "relative_motion_short_sides": round(relative_motion, 6),
        })
    output["contract_version"] = CONTRACT_VERSION
    output["track"] = track
    output["x2_3_identity_rescue"] = {
        "triggered": True,
        "trigger_reason": trigger_reason,
        "trigger_evidence": trigger_evidence,
        "original_x1_track_status": (x1_payload.get("summary") or {}).get("selected_observed_frames"),
        "rescue_candidate_count": sum(len(item.get("candidates") or []) for item in x1_payload.get("diagnostics") or []),
        "rescue_hypothesis_count": hypothesis_count,
        "selected_hypothesis_score": round(path.score, 6),
        "interaction_score": round(path.interaction_sum / max(len(path.candidates), 1), 6),
        "temporal_score": round(path.temporal_sum / max(len(path.candidates), 1), 6),
        "multi_eye_score": round(path.multi_eye_sum / max(len(path.candidates), 1), 6),
        "appearance_score": round(path.appearance_sum / max(len(path.candidates), 1), 6),
        "static_locus_risk": round(static_locus_risk(path.candidates, wrists, config), 6),
        "selected_side": trigger_evidence.get("selected_side"),
        "rescued_frames": records,
        "preserved_x1_frames": len(track) - len(records),
        "ablation": ablation,
        "config": asdict(config),
        "provenance": ["frozen_x1_candidate_graph", "x3_7_normalized_temporal_primitives", "frozen_human_ball_v1_decoder"],
    }
    output["summary"] = {**(output.get("summary") or {}), "x2_3_changed_frame_count": len(records)}
    return output


def _pose_rows_from_x2(x2_payload: dict[str, Any], side: str) -> list[dict[str, Any]]:
    from reference_v1.human_ball import JOINTS

    rows = []
    for relation in ((x2_payload.get("human_ball_release") or {}).get("contact_state_sequence") or []):
        points = [[0.0, 0.0] for _ in range(17)]
        confidence = [0.0] * 17
        ball_confidence = float(relation.get("ball_confidence") or 0.0)
        pose_confidence = min(1.0, float(relation.get("evidence_reliability") or 0.0) / max(ball_confidence, 1e-6)) if ball_confidence > 0 else 0.9
        for name, index in JOINTS[side].items():
            point = relation.get(name)
            if isinstance(point, (list, tuple)) and len(point) == 2:
                points[index] = [float(point[0]), float(point[1])]
                confidence[index] = pose_confidence
        rows.append({"frame_index": int(relation["frame"]), "analysis_pose": {"keypoints": points, "temporal_reliability": confidence}})
    return rows


def frozen_release_for_identity(identity: dict[str, Any], baseline_x2: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    side = _selected_side(baseline_x2)
    rows = _pose_rows_from_x2(baseline_x2, side) if side else []
    if not rows or side is None:
        raise ValueError("Cannot run frozen decoder without persisted pose relations")
    attempt = _decode_release_attempt(rows, identity, side, "analysis_pose", int(rows[0]["frame_index"]), int(rows[-1]["frame_index"]))
    human_ball = copy.deepcopy(baseline_x2.get("human_ball_release") or {})
    states, strict = list(attempt["states"]), dict(attempt["strict"])
    counts = {status: sum(item.get("ball_status") == status for item in states) for status in ("DETECTED", "INTERPOLATED", "MISSING", "AMBIGUOUS")}
    human_ball.update({
        "schema_version": "human_ball_release_v1+p_eye_x2_3_identity_rescue",
        "release_window": [attempt["start"], attempt["end"]],
        "contact_state_sequence": states,
        "contact_state_coverage": round(float(attempt["contact_coverage"]), 4),
        "strict_release": strict,
        "ball_rise_start": {"frame": attempt["ball_rise"], "status": "ok" if attempt["ball_rise"] is not None else "insufficient_data", "provenance": ["x2_3_rescued_identity"]},
        "release_region": {"start_frame": attempt["last_contact"], "end_frame": attempt["strict_frame"], "status": "ok" if attempt["valid_epoch"] else "insufficient_data"},
        "ball_track_quality": {"coverage": round(sum(counts.values()) / max(len(states), 1), 4), "counts": counts, "identity_selection_source": CONTRACT_VERSION, "identity_reselection_performed": True},
        "supporting_evidence": {**(human_ball.get("supporting_evidence") or {}), "last_likely_contact_frame": attempt["last_contact"], "strict_relation": attempt["by_frame"].get(attempt["strict_frame"]) if attempt["strict_frame"] is not None else None},
        "provenance": [*(human_ball.get("provenance") or []), CONTRACT_VERSION, "unchanged_persistent_separation_decoder_v1"],
    })
    release = copy.deepcopy(baseline_x2)
    release["human_ball_release"] = human_ball
    release["release_epoch"] = release_epoch_from_human_ball(human_ball, identity)
    release["trusted_flight"] = select_trusted_flight_candidate(identity, attempt["strict_frame"])
    release["x2_3_identity_contract"] = {"decoder_changed": False, "contact_thresholds_changed": False, "persistence_changed": False, "identity_input_contract": CONTRACT_VERSION}
    release["summary"] = {
        **(release.get("summary") or {}),
        "last_likely_contact_frame": attempt["last_contact"],
        "strict_release_frame": attempt["strict_frame"],
        "strict_release_status": strict.get("status"),
        "release_epoch_status": release["release_epoch"].get("status"),
        "release_epoch_frames": [release["release_epoch"].get("lower_frame"), release["release_epoch"].get("upper_frame")],
        "trusted_flight_status": release["trusted_flight"].get("status"),
        "trusted_flight_frames": [release["trusted_flight"].get("start_frame"), release["trusted_flight"].get("end_frame")],
    }
    return release, attempt


def evaluate_ablation(x1_payload: dict[str, Any], x2_payload: dict[str, Any], ablation: str, appearance_by_id: dict[str, tuple[float, ...]] | None = None, config: PreReleaseRescueConfig = PreReleaseRescueConfig()) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    pools = build_candidates(x1_payload)
    triggered, reason, evidence = rescue_trigger(x1_payload, x2_payload, pools, config)
    baseline_summary = x2_payload.get("summary") or {}
    if not triggered:
        return {"ablation": ablation, "rescue_triggered": False, "trigger_reason": reason, "changed_frames": 0, "strict_release_status": baseline_summary.get("strict_release_status"), "strict_release_frame": baseline_summary.get("strict_release_frame"), "release_epoch": baseline_summary.get("release_epoch_frames"), "trusted_flight_status": baseline_summary.get("trusted_flight_status"), "failure_reason": None}, None, None
    paths = search_hypotheses(x1_payload, x2_payload, pools, ablation, appearance_by_id, config)
    _, wrists = wrist_track_from_x2(x2_payload)
    evaluated = []
    for path in paths:
        identity = rescued_identity(x1_payload, path, wrists, reason, evidence, ablation, len(paths), config)
        release, attempt = frozen_release_for_identity(identity, x2_payload)
        evaluated.append((bool(attempt["valid_epoch"]), path.score, identity, release, attempt))
    evaluated.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not evaluated or not evaluated[0][0]:
        return {"ablation": ablation, "rescue_triggered": True, "trigger_reason": reason, "changed_frames": 0, "strict_release_status": "insufficient_data", "strict_release_frame": None, "release_epoch": [None, None], "trusted_flight_status": "INSUFFICIENT_DATA", "failure_reason": "no_rescue_hypothesis_passed_frozen_decoder"}, None, None
    _, _, identity, release, attempt = evaluated[0]
    rescue = identity["x2_3_identity_rescue"]
    rescue["original_hypothesis_score"] = None
    rescue["score_margin"] = None
    summary = {
        "ablation": ablation,
        "rescue_triggered": True,
        "trigger_reason": reason,
        "changed_frames": len(rescue["rescued_frames"]),
        "strict_release_status": attempt["strict"].get("status"),
        "strict_release_frame": attempt["strict_frame"],
        "release_epoch": [release["release_epoch"].get("lower_frame"), release["release_epoch"].get("upper_frame")],
        "trusted_flight_status": release["trusted_flight"].get("status"),
        "interaction_evidence_quality": "supported" if attempt["valid_epoch"] else "insufficient",
        "identity_continuity": round(rescue["temporal_score"], 6),
        "failure_reason": None,
    }
    return summary, identity, release
