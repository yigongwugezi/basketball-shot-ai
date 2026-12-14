from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np


CONTRACT_VERSION = "P-EYE-X2-HUMAN-BALL-TRUSTED-FLIGHT-V0.2"
DIRECT_OBSERVATION_TYPES = {
    "OBSERVED_MULTI_EYE",
    "OBSERVED_LOW_CONF_RESCUED",
}
AMBIGUOUS_OBSERVATION_TYPES = {"AMBIGUOUS"}
INTERPOLATED_OBSERVATION_TYPES = {"INTERPOLATED"}

PREFERRED_TRUSTED_FLIGHT_MIN_SECONDS = 0.35
PREFERRED_TRUSTED_FLIGHT_MAX_SECONDS = 0.50
PROVISIONAL_MINIMUM_SUPPORT_SECONDS = 0.30
PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS = 10
MAX_GAP_MEDIAN_MULTIPLIER = 2.5


def _clip01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def _fusion_evidence_score(item: dict[str, Any]) -> float:
    """Bounded identity-evidence score used by the frozen Human-Ball V1 decoder.

    V0.1's local_fusion_score is preferred because raw detector confidences from
    low-threshold candidate pools are intentionally not calibrated as a
    downstream reliability probability.
    """
    for key in ("local_fusion_score", "detector_score", "raw_confidence"):
        if item.get(key) is not None:
            return _clip01(item.get(key))
    return 0.0


def _point_status(observation_type: str | None) -> str:
    if observation_type in DIRECT_OBSERVATION_TYPES:
        return "DETECTED"
    if observation_type in AMBIGUOUS_OBSERVATION_TYPES:
        return "AMBIGUOUS"
    if observation_type in INTERPOLATED_OBSERVATION_TYPES:
        return "INTERPOLATED"
    return "MISSING"


def _missing_point(frame: int) -> dict[str, Any]:
    return {
        "frame": frame,
        "center": None,
        "bbox": None,
        "diameter": None,
        "confidence": None,
        "ball_status": "MISSING",
        "track_score": None,
        "provenance": ["p_eye_x1_no_selected_observation"],
    }


def fusion_track_to_human_ball_points(
    fusion_payload: dict[str, Any],
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> list[dict[str, Any]]:
    """Adapt the selected P-EYE track to the frozen Human-Ball V1 relation schema.

    Identity selection is *not* repeated here. Ambiguous and interpolated
    provenance is preserved instead of being silently converted to detections.
    """
    track = list(fusion_payload.get("track") or [])
    if not track:
        return []

    indexed = {int(item["frame_index"]): item for item in track}
    first = min(indexed)
    last = max(indexed)
    start = first if start_frame is None else max(first, int(start_frame))
    end = last if end_frame is None else min(last, int(end_frame))
    if end < start:
        return []

    points: list[dict[str, Any]] = []
    for frame in range(start, end + 1):
        item = indexed.get(frame)
        if item is None:
            points.append(_missing_point(frame))
            continue

        status = _point_status(item.get("observation_type"))
        center_x = item.get("center_x_px")
        center_y = item.get("center_y_px")
        diameter = item.get("apparent_short_side_px")
        bbox = item.get("bbox_xyxy")

        if center_x is None or center_y is None or diameter is None:
            points.append(_missing_point(frame))
            continue

        confidence = (
            0.0
            if status == "INTERPOLATED"
            else _fusion_evidence_score(item)
        )
        points.append(
            {
                "frame": frame,
                "center": [float(center_x), float(center_y)],
                "bbox": [float(v) for v in bbox] if bbox is not None else None,
                "diameter": float(diameter),
                "confidence": confidence,
                "ball_status": status,
                "track_score": (
                    float(item["path_conditioned_score"])
                    if item.get("path_conditioned_score") is not None
                    else None
                ),
                "provenance": [
                    "p_eye_x1_temporal_identity_fusion_v0_1",
                    f"p_eye_observation_type:{item.get('observation_type')}",
                    "human_ball_reliability_uses_local_fusion_score",
                ],
            }
        )
    return points


def _release_search_windows(
    first_frame: int,
    last_frame: int,
    pose_frame: int,
) -> list[tuple[int, int]]:
    """Progressively relax the frozen V0 pose-centered release window.

    V0 used [pose-18, pose+20] as a hard crop. V0.1 keeps that exact window as
    the first attempt, then doubles only the search extent when the frozen
    Human-Ball decoder cannot establish a supported contact->separation epoch.
    The expansion terminates at the full overlapping track. No contact/release
    thresholds are changed.
    """
    first = int(first_frame)
    last = int(last_frame)
    pose = int(pose_frame)
    if last < first:
        return []

    before = 18
    after = 20
    windows: list[tuple[int, int]] = []
    while True:
        window = (max(first, pose - before), min(last, pose + after))
        if not windows or windows[-1] != window:
            windows.append(window)
        if window == (first, last):
            break
        before *= 2
        after *= 2
    return windows


def _pose_release_score_for_side(
    signals: list[dict[str, Any]],
    side: str,
    fps: float,
) -> tuple[np.ndarray, int]:
    """Apply the frozen Reference V1 pose-release formula to one arm."""
    from reference_v1.analysis import _normalize, _smooth

    elbow_raw = np.asarray(
        [signal[f"{side}_elbow"] for signal in signals],
        dtype=float,
    )
    wrist_raw = np.asarray(
        [signal[f"{side}_wrist_height"] for signal in signals],
        dtype=float,
    )
    elbow = _smooth(elbow_raw)
    wrist = _smooth(wrist_raw)
    wrist_velocity = np.gradient(wrist) * float(fps)
    score = (
        0.40 * _normalize(wrist)
        + 0.30 * _normalize(elbow)
        + 0.30 * _normalize(wrist_velocity)
    )
    count = len(signals)
    start = max(0, round(count * 0.15))
    stop = max(start + 1, min(count, round(count * 0.9)))
    index = start + int(np.argmax(score[start:stop]))
    return score, index


def _decode_release_attempt(
    rows: list[dict[str, Any]],
    fusion_payload: dict[str, Any],
    shooting_side: str,
    pose_key: str,
    start: int,
    end: int,
) -> dict[str, Any]:
    from reference_v1.human_ball import (
        build_relations,
        decode_contact_states,
        find_ball_rise,
    )

    track = fusion_track_to_human_ball_points(
        fusion_payload,
        start_frame=start,
        end_frame=end,
    )
    relations = build_relations(rows, track, shooting_side, pose_key)
    states, strict = decode_contact_states(relations)
    by_frame = {int(item["frame"]): item for item in states}
    ball_rise = find_ball_rise(states)
    last_contact = max(
        (
            int(item["frame"])
            for item in states
            if item.get("contact_state") == "LIKELY_CONTACT"
        ),
        default=None,
    )
    strict_frame = strict.get("frame")
    strict_frame = int(strict_frame) if strict_frame is not None else None

    distances = [
        float(item["wrist_ball_distance_diameters"])
        for item in states
        if item.get("wrist_ball_distance_diameters") is not None
        and math.isfinite(float(item["wrist_ball_distance_diameters"]))
    ]
    contact_coverage = (
        sum(item.get("contact_state") != "UNKNOWN" for item in states) / len(states)
        if states
        else 0.0
    )
    valid_epoch = (
        last_contact is not None
        and strict_frame is not None
        and strict_frame >= last_contact
    )
    return {
        "shooting_side": shooting_side,
        "start": int(start),
        "end": int(end),
        "track": track,
        "states": states,
        "strict": strict,
        "strict_frame": strict_frame,
        "by_frame": by_frame,
        "ball_rise": ball_rise,
        "last_contact": last_contact,
        "contact_coverage": float(contact_coverage),
        "minimum_wrist_ball_distance_diameters": min(distances) if distances else None,
        "valid_epoch": bool(valid_epoch),
    }


def _attempt_rank(
    attempt: dict[str, Any],
    *,
    pose_frame: int,
    pose_preferred_side: str,
) -> tuple[float, float, int]:
    distance = attempt.get("minimum_wrist_ball_distance_diameters")
    distance_rank = float(distance) if distance is not None else float("inf")
    strict_frame = attempt.get("strict_frame")
    temporal_rank = (
        abs(int(strict_frame) - int(pose_frame))
        if strict_frame is not None
        else float("inf")
    )
    preferred_rank = 0 if attempt.get("shooting_side") == pose_preferred_side else 1
    return distance_rank, float(temporal_rank), preferred_rank


def build_human_ball_release_from_fused_track(
    rows: list[dict[str, Any]],
    signals: list[dict[str, Any]],
    shooting_side: str,
    pose_key: str,
    pose_only_index: int,
    release_score: np.ndarray,
    fps: float,
    fusion_payload: dict[str, Any],
) -> dict[str, Any]:
    """Run frozen Human-Ball V1 with adaptive search and two-arm arbitration.

    X2 V0 treated the pose-only release as a hard temporal gate. If pose release
    was late, the contact evidence could already be gone before the window even
    opened. V0.2 keeps the exact frozen V0 window first, expands it only after
    decoder abstention, and evaluates the opposite arm only as a rescue path when
    the pose-preferred arm cannot establish a supported epoch at that level.

    No Human-Ball contact thresholds, persistence, or P-EYE X1 parameters are
    changed. Pose release remains a soft temporal prior rather than a hard crop.
    """
    preferred_side = str(shooting_side)
    pose_only_frame_preferred = int(signals[pose_only_index]["frame_index"])
    track_items = list(fusion_payload.get("track") or [])
    if not track_items:
        raise ValueError("P-EYE fused track is empty")
    first_frame = max(
        int(rows[0]["frame_index"]),
        min(int(item["frame_index"]) for item in track_items),
    )
    last_frame = min(
        int(rows[-1]["frame_index"]),
        max(int(item["frame_index"]) for item in track_items),
    )
    windows = _release_search_windows(
        first_frame,
        last_frame,
        pose_only_frame_preferred,
    )

    sides = [preferred_side]
    opposite = "right" if preferred_side == "left" else "left"
    if opposite not in sides:
        sides.append(opposite)

    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_level: int | None = None
    for level, (start, end) in enumerate(windows):
        level_attempts = [
            _decode_release_attempt(
                rows,
                fusion_payload,
                side,
                pose_key,
                start,
                end,
            )
            for side in sides
        ]
        attempts.extend(level_attempts)
        # Arm arbitration is intentionally asymmetric. The pose-selected arm is
        # the primary semantic hypothesis; the opposite arm is rescue-only.
        # A geometrically closer off-hand can transiently pass the frozen contact
        # decoder during a two-hand set, so it must not displace a valid preferred
        # arm epoch merely by having a smaller minimum wrist-ball distance.
        preferred_attempt = next(
            attempt
            for attempt in level_attempts
            if attempt["shooting_side"] == preferred_side
        )
        if preferred_attempt["valid_epoch"]:
            selected = preferred_attempt
            selected_level = level
            break

        rescue_attempts = [
            attempt
            for attempt in level_attempts
            if attempt["shooting_side"] != preferred_side
            and attempt["valid_epoch"]
        ]
        if rescue_attempts:
            selected = min(
                rescue_attempts,
                key=lambda attempt: _attempt_rank(
                    attempt,
                    pose_frame=pose_only_frame_preferred,
                    pose_preferred_side=preferred_side,
                ),
            )
            selected_level = level
            break

    if selected is None:
        # Preserve explicit abstention, but retain the strongest diagnostic
        # attempt. Prefer any strict evidence, then contact coverage / proximity.
        selected = min(
            attempts,
            key=lambda attempt: (
                0 if attempt.get("strict_frame") is not None else 1,
                -float(attempt.get("contact_coverage") or 0.0),
                *_attempt_rank(
                    attempt,
                    pose_frame=pose_only_frame_preferred,
                    pose_preferred_side=preferred_side,
                ),
            ),
        )
        selected_level = len(windows) - 1 if windows else None

    selected_side = str(selected["shooting_side"])
    if selected_side == preferred_side:
        selected_release_score = release_score
        selected_pose_only_index = int(pose_only_index)
    else:
        selected_release_score, selected_pose_only_index = _pose_release_score_for_side(
            signals,
            selected_side,
            fps,
        )
    selected_pose_only_frame = int(signals[selected_pose_only_index]["frame_index"])

    states = list(selected["states"])
    strict = dict(selected["strict"])
    by_frame = dict(selected["by_frame"])
    ball_rise = selected.get("ball_rise")
    last_contact = selected.get("last_contact")
    strict_frame = selected.get("strict_frame")
    release_region_start = last_contact if last_contact is not None else ball_rise
    release_region_end = strict_frame

    constrained_indices = [
        index
        for index, signal in enumerate(signals)
        if release_region_start is not None
        and release_region_end is not None
        and release_region_start
        <= int(signal["frame_index"])
        <= release_region_end
    ]
    if constrained_indices:
        pose_index = max(
            constrained_indices,
            key=lambda index: float(selected_release_score[index]),
        )
        pose_source = "p_eye_x1_human_ball_constrained_pose_release_v0_2"
    else:
        pose_index = selected_pose_only_index
        pose_source = "pose_only_fallback"

    pose_frame = int(signals[pose_index]["frame_index"])
    counts = {
        status: sum(item["ball_status"] == status for item in states)
        for status in ("DETECTED", "INTERPOLATED", "MISSING", "AMBIGUOUS")
    }
    supported = counts["DETECTED"] + counts["INTERPOLATED"] + counts["AMBIGUOUS"]
    coverage = supported / len(states) if states else 0.0
    contact_coverage = float(selected.get("contact_coverage") or 0.0)

    uncertainty: list[str] = []
    if coverage < 0.5:
        uncertainty.append("low_ball_track_coverage")
    if strict_frame is None:
        uncertainty.append("strict_release_abstained")
    if pose_source == "pose_only_fallback":
        uncertainty.append("pose_release_ball_constraint_unavailable")
    if selected_level is not None and selected_level > 0:
        uncertainty.append("pose_centered_window_required_expansion")
    if selected_side != preferred_side:
        uncertainty.append("human_ball_opposite_arm_rescue")

    search_attempts = [
        {
            "level": next(
                (
                    idx
                    for idx, window in enumerate(windows)
                    if window == (int(attempt["start"]), int(attempt["end"]))
                ),
                None,
            ),
            "window": [int(attempt["start"]), int(attempt["end"])],
            "shooting_side": attempt["shooting_side"],
            "valid_epoch": bool(attempt["valid_epoch"]),
            "last_likely_contact_frame": attempt.get("last_contact"),
            "strict_release_frame": attempt.get("strict_frame"),
            "contact_state_coverage": round(float(attempt.get("contact_coverage") or 0.0), 4),
            "minimum_wrist_ball_distance_diameters": (
                round(float(attempt["minimum_wrist_ball_distance_diameters"]), 4)
                if attempt.get("minimum_wrist_ball_distance_diameters") is not None
                else None
            ),
        }
        for attempt in attempts
    ]

    return {
        "schema_version": "human_ball_release_v1+p_eye_x1_bridge_v0_2",
        "release_window": [int(selected["start"]), int(selected["end"])],
        "release_search": {
            "strategy": "POSE_SOFT_PRIOR_PROGRESSIVE_EXPANSION_PREFERRED_ARM_FIRST",
            "frozen_initial_window_offsets": [-18, 20],
            "expansion_rule": "double temporal extent only after frozen decoder abstention",
            "arm_arbitration_policy": "pose-preferred arm first; opposite arm rescue only after preferred-arm abstention at same level",
            "pose_preferred_side": preferred_side,
            "selected_side": selected_side,
            "selected_expansion_level": selected_level,
            "attempts": search_attempts,
            "human_ball_thresholds_changed": False,
            "persistence_changed": False,
        },
        "ball_track_quality": {
            "coverage": round(coverage, 4),
            "counts": counts,
            "identity_selection_source": "P-EYE Temporal Identity Fusion V0.1",
            "identity_reselection_performed": False,
        },
        "ball_track_status": (
            "ok"
            if coverage >= 0.7
            else "partial"
            if coverage >= 0.4
            else "insufficient_data"
        ),
        "contact_state_coverage": round(contact_coverage, 4),
        "contact_state_sequence": states,
        "ball_rise_start": {
            "frame": ball_rise,
            "status": "ok" if ball_rise is not None else "insufficient_data",
            "provenance": ["p_eye_x1_selected_track"],
        },
        "release_region": {
            "start_frame": release_region_start,
            "end_frame": release_region_end,
            "status": (
                "ok"
                if release_region_start is not None and release_region_end is not None
                else "insufficient_data"
            ),
        },
        "release_pose": {
            "frame": pose_frame,
            "pose_only_frame": selected_pose_only_frame,
            "pose_preferred_side_frame": pose_only_frame_preferred,
            "status": "ok",
            "confidence": round(
                float(
                    np.clip(
                        0.55 * selected_release_score[pose_index] + 0.45 * coverage,
                        0,
                        1,
                    )
                ),
                3,
            ),
            "source": pose_source,
            "shooting_side": selected_side,
            "provenance": [
                "reference_v1_pose_temporal_signal",
                pose_source,
                "p_eye_x1_temporal_identity_fusion_v0_1",
            ],
        },
        "strict_release": strict,
        "supporting_evidence": {
            "last_likely_contact_frame": last_contact,
            "strict_relation": by_frame.get(strict_frame) if strict_frame is not None else None,
            "pose_only_score": round(float(selected_release_score[selected_pose_only_index]), 4),
            "selected_pose_score": round(float(selected_release_score[pose_index]), 4),
        },
        "uncertainty": uncertainty,
        "provenance": [
            "p_eye_x1_temporal_identity_fusion_v0_1",
            "rtmpose_shooting_arm",
            "human_ball_contact_state_v1",
            "persistent_separation_decoder_v1",
            "pose_soft_prior_progressive_expansion_v0_2",
        ],
        "fps": fps,
    }

def _timestamp_by_frame(
    fusion_payload: dict[str, Any],
) -> dict[int, float]:
    output: dict[int, float] = {}
    for item in fusion_payload.get("track") or []:
        if item.get("timestamp") is None:
            continue
        output[int(item["frame_index"])] = float(item["timestamp"])
    return output


def release_epoch_from_human_ball(
    human_ball_release: dict[str, Any],
    fusion_payload: dict[str, Any],
) -> dict[str, Any]:
    """Interval-valued ReleaseEpoch: last likely contact -> persistent separation."""
    last_contact = (
        human_ball_release.get("supporting_evidence") or {}
    ).get("last_likely_contact_frame")
    strict = human_ball_release.get("strict_release") or {}
    strict_frame = strict.get("frame")
    if last_contact is None or strict_frame is None:
        return {
            "status": "INSUFFICIENT_DATA",
            "lower_frame": last_contact,
            "upper_frame": strict_frame,
            "lower_time_s": None,
            "upper_time_s": None,
            "representative_time_s": None,
            "uncertainty_ms": None,
            "reason": "ReleaseEpoch requires both last likely contact and persistent supported separation.",
        }

    lower_frame = int(last_contact)
    upper_frame = int(strict_frame)
    if upper_frame < lower_frame:
        return {
            "status": "UNRELIABLE",
            "lower_frame": lower_frame,
            "upper_frame": upper_frame,
            "lower_time_s": None,
            "upper_time_s": None,
            "representative_time_s": None,
            "uncertainty_ms": None,
            "reason": "Persistent separation precedes last likely contact.",
        }

    timestamps = _timestamp_by_frame(fusion_payload)
    lower_time = timestamps.get(lower_frame)
    upper_time = timestamps.get(upper_frame)
    if lower_time is None or upper_time is None:
        return {
            "status": "INSUFFICIENT_DATA",
            "lower_frame": lower_frame,
            "upper_frame": upper_frame,
            "lower_time_s": lower_time,
            "upper_time_s": upper_time,
            "representative_time_s": None,
            "uncertainty_ms": None,
            "reason": "Fusion timestamps are missing at a ReleaseEpoch bound.",
        }

    representative = (lower_time + upper_time) / 2.0
    return {
        "status": "INTERVAL",
        "lower_frame": lower_frame,
        "upper_frame": upper_frame,
        "lower_time_s": lower_time,
        "upper_time_s": upper_time,
        "representative_time_s": representative,
        "uncertainty_ms": (upper_time - lower_time) * 1000.0,
        "reason": (
            "Last supported likely-contact evidence to earliest persistent "
            "supported separation; no single-frame physical release is claimed."
        ),
        "provenance": [
            "human_ball_contact_state_v1",
            "p_eye_x1_temporal_identity_fusion_v0_1",
        ],
    }


def _direct_post_release_observations(
    fusion_payload: dict[str, Any],
    release_frame: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    observations: list[dict[str, Any]] = []
    excluded = {"ambiguous": 0, "interpolated": 0, "other": 0}
    for item in fusion_payload.get("track") or []:
        frame = int(item["frame_index"])
        if frame <= release_frame:
            continue
        observation_type = item.get("observation_type")
        if observation_type in AMBIGUOUS_OBSERVATION_TYPES:
            excluded["ambiguous"] += 1
            continue
        if observation_type in INTERPOLATED_OBSERVATION_TYPES:
            excluded["interpolated"] += 1
            continue
        if observation_type not in DIRECT_OBSERVATION_TYPES:
            excluded["other"] += 1
            continue
        if (
            item.get("timestamp") is None
            or item.get("center_x_px") is None
            or item.get("center_y_px") is None
        ):
            excluded["other"] += 1
            continue
        observations.append(
            {
                "frame_index": frame,
                "timestamp": float(item["timestamp"]),
                "center_x_px": float(item["center_x_px"]),
                "center_y_px": float(item["center_y_px"]),
                "apparent_short_side_px": (
                    float(item["apparent_short_side_px"])
                    if item.get("apparent_short_side_px") is not None
                    else None
                ),
                "bbox_xyxy": item.get("bbox_xyxy"),
                "observation_type": observation_type,
                "raw_confidence": float(item.get("raw_confidence") or 0.0),
                "sources": list(item.get("sources") or []),
                "is_strong_anchor": bool(item.get("is_strong_anchor")),
            }
        )
    observations.sort(key=lambda item: item["timestamp"])
    return observations, excluded


def _split_continuous_segments(
    observations: list[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], float | None]:
    if len(observations) < 2:
        return ([observations] if observations else []), None
    gaps = [
        observations[index + 1]["timestamp"] - observations[index]["timestamp"]
        for index in range(len(observations) - 1)
    ]
    positive = [gap for gap in gaps if gap > 0]
    if not positive:
        return [observations], None
    cadence = statistics.median(positive)
    allowed_gap = max(0.001, cadence * MAX_GAP_MEDIAN_MULTIPLIER)

    segments: list[list[dict[str, Any]]] = [[]]
    for item in observations:
        if (
            segments[-1]
            and item["timestamp"] - segments[-1][-1]["timestamp"] > allowed_gap
        ):
            segments.append([])
        segments[-1].append(item)
    return segments, allowed_gap


def _earliest_measurement_window(
    segment: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not segment:
        return []
    start_time = segment[0]["timestamp"]
    window = [
        item
        for item in segment
        if item["timestamp"] - start_time
        <= PREFERRED_TRUSTED_FLIGHT_MAX_SECONDS + 1e-9
    ]
    if len(window) < PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS:
        return []
    span = window[-1]["timestamp"] - window[0]["timestamp"]
    if span < PROVISIONAL_MINIMUM_SUPPORT_SECONDS:
        return []
    return window


def trusted_flight_identity_evidence(
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Require direct, non-static basketball evidence before TrustedFlight."""
    early = observations[:PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS]
    if len(early) < PROVISIONAL_MINIMUM_USABLE_OBSERVATIONS:
        return {"status": "WITHHELD", "reason": "insufficient_direct_early_flight_observations"}
    confidence = statistics.mean(float(item.get("raw_confidence") or 0.0) for item in early)
    scale = max(statistics.median(item["apparent_short_side_px"] or 8.0 for item in early), 1.0)
    motion = max(
        math.hypot(a["center_x_px"] - b["center_x_px"], a["center_y_px"] - b["center_y_px"])
        for a in early for b in early
    ) / scale
    multi_eye_fraction = sum(
        len(set(item.get("sources") or [])) >= 2 for item in early
    ) / len(early)
    vectors: list[tuple[float, float] | None] = []
    for previous, current in zip(early, early[1:]):
        dx = float(current["center_x_px"]) - float(previous["center_x_px"])
        dy = float(current["center_y_px"]) - float(previous["center_y_px"])
        step = math.hypot(dx, dy)
        step_scale = max(
            float(previous.get("apparent_short_side_px") or 0),
            float(current.get("apparent_short_side_px") or 0),
            1.0,
        )
        vectors.append((dx, dy) if step >= 0.1 * step_scale else None)
    abrupt_reversals = sum(
        (left[0] * right[0] + left[1] * right[1])
        / (math.hypot(*left) * math.hypot(*right)) < -0.5
        for left, right in zip(vectors, vectors[1:])
        if left is not None and right is not None
    )
    evidence = {
        "mean_raw_confidence": round(confidence, 4),
        "early_motion_diameters": round(motion, 4),
        "early_multi_eye_fraction": round(multi_eye_fraction, 4),
        "abrupt_direction_reversal_count": abrupt_reversals,
    }
    # A shallow camera-space arc can move less than two apparent diameters in
    # the first half-second. Admit that case only with strong, persistent
    # agreement from multiple independent eyes; single-eye slow traces remain
    # indistinguishable from static court or hoop texture.
    high_confidence_multi_eye_slow_arc = (
        confidence >= 0.50
        and multi_eye_fraction >= 0.75
        and motion >= 1.25
    )
    if confidence < 0.15 or (motion < 2.0 and not high_confidence_multi_eye_slow_arc):
        return {"status": "WITHHELD", "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence", **evidence}
    if abrupt_reversals >= 2:
        return {"status": "WITHHELD", "reason": "direct_flight_has_repeated_abrupt_direction_reversals", **evidence}
    return {"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient", **evidence}


def select_trusted_flight_candidate(
    fusion_payload: dict[str, Any],
    strict_release_frame: int | None,
) -> dict[str, Any]:
    """Select early, direct, post-separation temporal support for measurement.

    This stage qualifies temporal/identity support only. It deliberately does
    not turn fused detector boxes into metric basketball diameter measurements.
    """
    if strict_release_frame is None:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": "TrustedFlight requires a supported strict release frame.",
            "start_frame": None,
            "end_frame": None,
            "point_count": 0,
            "temporal_span_ms": None,
        }

    observations, excluded = _direct_post_release_observations(
        fusion_payload,
        int(strict_release_frame),
    )
    segments, allowed_gap = _split_continuous_segments(observations)

    chosen: list[dict[str, Any]] = []
    for segment in segments:
        candidate = _earliest_measurement_window(segment)
        if candidate:
            chosen = candidate
            break

    if not chosen:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": (
                "No early post-release direct-observation segment satisfies "
                "the provisional 0.30 s / 10-observation support gate."
            ),
            "start_frame": None,
            "end_frame": None,
            "point_count": 0,
            "temporal_span_ms": None,
            "direct_post_release_observation_count": len(observations),
            "excluded_post_release": excluded,
            "allowed_gap_s": allowed_gap,
            "quality_flags": [
                "p_eye_identity_supported",
                "direct_observations_only",
                "metric_geometry_not_yet_qualified",
            ],
        }

    identity_evidence = trusted_flight_identity_evidence(chosen)
    if identity_evidence["status"] != "AVAILABLE":
        return {
            "status": "WITHHELD",
            "start_frame": None,
            "end_frame": None,
            "point_count": 0,
            "temporal_span_ms": None,
            "direct_post_release_observation_count": len(observations),
            "excluded_post_release": excluded,
            "allowed_gap_s": allowed_gap,
            "identity_evidence": identity_evidence,
            "quality_flags": ["direct_observations_only", "identity_evidence_insufficient"],
            "reason": identity_evidence["reason"],
        }

    span_s = chosen[-1]["timestamp"] - chosen[0]["timestamp"]
    preferred = (
        PREFERRED_TRUSTED_FLIGHT_MIN_SECONDS
        <= span_s
        <= PREFERRED_TRUSTED_FLIGHT_MAX_SECONDS + 1e-9
    )
    return {
        "status": "AVAILABLE",
        "start_frame": chosen[0]["frame_index"],
        "end_frame": chosen[-1]["frame_index"],
        "start_time_s": chosen[0]["timestamp"],
        "end_time_s": chosen[-1]["timestamp"],
        "point_count": len(chosen),
        "temporal_span_ms": span_s * 1000.0,
        "preferred_support_window": preferred,
        "direct_post_release_observation_count": len(observations),
        "excluded_post_release": excluded,
        "allowed_gap_s": allowed_gap,
        "frames": [item["frame_index"] for item in chosen],
        "strong_anchor_count": sum(item["is_strong_anchor"] for item in chosen),
        "identity_evidence": identity_evidence,
        "quality_flags": [
            "p_eye_identity_supported",
            "direct_observations_only",
            "ambiguous_not_counted_as_metric_observation",
            "interpolated_not_counted_as_metric_observation",
            "early_free_flight_window",
            "metric_geometry_not_yet_qualified",
        ],
        "reason": (
            "Earliest continuous direct-observation window after persistent "
            "Human-Ball separation; capped at 0.50 s for early flight support."
        ),
    }
