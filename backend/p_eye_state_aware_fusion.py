from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from math import exp, hypot, log
from typing import Any

import numpy as np


CONTRACT_VERSION = "P-EYE-X3-STATE-AWARE-OFFLINE-FUSION-V0.7"


class ShotState(str, Enum):
    PRE_RELEASE_UNKNOWN = "PRE_RELEASE_UNKNOWN"
    HAND_COUPLED = "HAND_COUPLED"
    SEPARATING = "SEPARATING"
    FREE_FLIGHT = "FREE_FLIGHT"
    NEAR_RIM = "NEAR_RIM"


@dataclass(frozen=True, slots=True)
class StateAwareFusionConfig:
    """X3.7 configuration derived from structural failure classes, not clip tuning.

    CANONICAL_EYE_TEST_01/02 exposed X3 V0, and TEST_03/04 exposed later
    identity/release failures. All four are regression-only from this version
    onward. Numeric parameter tuning on those canonical clips remains forbidden.
    """

    beam_width: int = 12
    max_candidates_per_frame: int = 12
    max_missing_gap_frames: int = 2
    missing_penalty: float = 0.55
    detector_weight: float = 0.34
    bidirectional_weight: float = 0.26
    source_consensus_weight: float = 0.12
    raw_confidence_weight: float = 0.08
    x1_anchor_bonus: float = 0.18
    x1_selected_bonus: float = 0.06
    hand_evidence_weight: float = 0.34
    separating_evidence_weight: float = 0.28
    free_flight_physics_weight: float = 0.30
    motion_weight_hand: float = 0.22
    motion_weight_separating: float = 0.34
    motion_weight_free: float = 0.48
    size_weight: float = 0.10
    first_step_motion_scale_short_sides: float = 6.0
    predicted_motion_scale_short_sides: float = 3.0
    size_log_scale: float = 0.40
    hand_distance_scale_diameters: float = 2.5
    separating_distance_growth_scale: float = 0.45
    physics_residual_scale_short_sides: float = 2.5
    physics_prior_max_seconds: float = 0.65
    physics_prior_min_points: int = 5
    ambiguity_margin: float = 0.10
    reacquisition_bonus: float = 0.18
    near_rim_activation_radius_diameters: float = 6.0
    # Inherited from X1 V0.1 hard no-teleport semantics.  X3.1 adds one
    # apparent-ball-diameter of center/scale uncertainty before rejecting an
    # edge, then keeps the result as a hard feasibility decision.
    max_speed_short_sides_per_second: float = 100.0
    point_speed_gate_px_per_second: float = 4800.0
    fallback_fps_for_gate: float = 30.0
    localization_uncertainty_short_sides: float = 1.0
    # X3 is a conservative refinement of the already-validated X1 identity.
    # An alternative segment may override X1 only with explicit direct
    # evidence.  Thresholds inherit X1 V0.1 anchor/low-confidence semantics.
    override_anchor_raw_confidence: float = 0.50
    override_anchor_detector_score: float = 0.75
    override_anchor_min_sources: int = 2
    override_support_raw_confidence: float = 0.25
    override_support_min_sources: int = 2
    override_support_min_consecutive_frames: int = 2


@dataclass(frozen=True, slots=True)
class Candidate:
    frame_index: int
    timestamp: float | None
    observation_id: str
    center_x: float
    center_y: float
    short_side: float | None
    raw_confidence: float
    detector_score: float
    sources: tuple[str, ...]
    forward_support: float
    backward_support: float
    is_x1_selected: bool = False
    is_x1_anchor: bool = False


@dataclass(slots=True)
class _Hypothesis:
    score: float
    path: list[Candidate | None]
    missing_run: int = 0
    last_observation: Candidate | None = None
    previous_observation: Candidate | None = None
    last_wrist: tuple[float, float] | None = None
    previous_wrist: tuple[float, float] | None = None
    reacquisition_frames: list[int] | None = None

    def __post_init__(self) -> None:
        if self.reacquisition_frames is None:
            self.reacquisition_frames = []


def _clip01(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _state_by_frame(x2_payload: dict[str, Any], x1_payload: dict[str, Any]) -> dict[int, ShotState]:
    """Build semantic states without pretending absent Human-Ball evidence exists.

    X3 V0 labelled every pre-release frame HAND_COUPLED, even when the frozen
    Human-Ball window had no wrist/contact evidence there.  That gave a neutral
    0.5 hand score the appearance of semantic support.  V0.1 exposes those
    frames as PRE_RELEASE_UNKNOWN.
    """
    track = list(x1_payload.get("track") or [])
    frames = [int(item["frame_index"]) for item in track]
    if not frames:
        return {}
    first, last = min(frames), max(frames)

    human_ball = x2_payload.get("human_ball_release") or {}
    sequence = human_ball.get("contact_state_sequence") or []
    decoded = {int(item["frame"]): str(item.get("contact_state") or "UNKNOWN") for item in sequence}
    last_contact = (human_ball.get("supporting_evidence") or {}).get("last_likely_contact_frame")
    strict_release = (human_ball.get("strict_release") or {}).get("frame")

    states: dict[int, ShotState] = {}
    for frame in range(first, last + 1):
        contact = decoded.get(frame)
        if contact == "LIKELY_CONTACT":
            state = ShotState.HAND_COUPLED
        elif contact == "SEPARATING":
            state = ShotState.SEPARATING
        elif contact == "NO_CONTACT":
            state = ShotState.FREE_FLIGHT
        elif strict_release is not None and frame > int(strict_release):
            state = ShotState.FREE_FLIGHT
        elif last_contact is not None and strict_release is not None and int(last_contact) < frame <= int(strict_release):
            state = ShotState.SEPARATING
        else:
            state = ShotState.PRE_RELEASE_UNKNOWN
        states[frame] = state
    return states


def _wrist_by_frame(x2_payload: dict[str, Any]) -> dict[int, tuple[float, float]]:
    sequence = ((x2_payload.get("human_ball_release") or {}).get("contact_state_sequence") or [])
    output: dict[int, tuple[float, float]] = {}
    for item in sequence:
        wrist = item.get("wrist")
        if isinstance(wrist, (list, tuple)) and len(wrist) == 2:
            output[int(item["frame"])] = (float(wrist[0]), float(wrist[1]))
    return output


def _rim_by_frame(x2_payload: dict[str, Any]) -> dict[int, tuple[float, float]]:
    raw = x2_payload.get("rim_evidence") or {}
    output: dict[int, tuple[float, float]] = {}
    for item in raw.get("frames") or []:
        center = item.get("center") or item.get("center_px")
        if isinstance(center, (list, tuple)) and len(center) == 2:
            output[int(item["frame_index"])] = (float(center[0]), float(center[1]))
    return output


def _timestamps(x1_payload: dict[str, Any]) -> dict[int, float]:
    return {
        int(item["frame_index"]): float(item["timestamp"])
        for item in x1_payload.get("track") or []
        if item.get("timestamp") is not None
    }


def _selected_x1(x1_payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(item["frame_index"]): item for item in x1_payload.get("track") or []}


def build_candidates(x1_payload: dict[str, Any], config: StateAwareFusionConfig = StateAwareFusionConfig()) -> dict[int, list[Candidate]]:
    diagnostics = list(x1_payload.get("diagnostics") or [])
    x1_selected = _selected_x1(x1_payload)
    timestamps = _timestamps(x1_payload)
    output: dict[int, list[Candidate]] = {}
    for frame_diag in diagnostics:
        frame = int(frame_diag["frame_index"])
        selected = x1_selected.get(frame) or {}
        selected_id = selected.get("observation_id")
        candidates: list[Candidate] = []
        for item in frame_diag.get("candidates") or []:
            observation_id = str(item["observation_id"])
            candidate = Candidate(
                frame_index=frame,
                timestamp=timestamps.get(frame),
                observation_id=observation_id,
                center_x=float(item["center_x_px"]),
                center_y=float(item["center_y_px"]),
                short_side=float(item["short_side_px"]) if item.get("short_side_px") is not None else None,
                raw_confidence=_clip01(item.get("raw_confidence")),
                detector_score=_clip01(item.get("detector_score")),
                sources=tuple(item.get("sources") or []),
                forward_support=_clip01(item.get("forward_support")),
                backward_support=_clip01(item.get("backward_support")),
                is_x1_selected=observation_id == selected_id,
                is_x1_anchor=observation_id == selected_id and bool(selected.get("is_strong_anchor")),
            )
            candidates.append(candidate)
        candidates.sort(key=lambda item: _base_score(item, config), reverse=True)
        kept = candidates[: config.max_candidates_per_frame]
        selected_candidate = next((item for item in candidates if item.is_x1_selected), None)
        if selected_candidate is not None and all(item.observation_id != selected_candidate.observation_id for item in kept):
            kept.append(selected_candidate)
        output[frame] = kept
    return output


def _base_score(candidate: Candidate, config: StateAwareFusionConfig) -> float:
    bidirectional = (candidate.forward_support + candidate.backward_support) / 2.0
    source_consensus = 1.0 - exp(-max(0, len(candidate.sources) - 1))
    return (
        config.detector_weight * candidate.detector_score
        + config.bidirectional_weight * bidirectional
        + config.source_consensus_weight * source_consensus
        + config.raw_confidence_weight * candidate.raw_confidence
        + (config.x1_anchor_bonus if candidate.is_x1_anchor else 0.0)
        + (config.x1_selected_bonus if candidate.is_x1_selected else 0.0)
    )


def _independent_base_score(candidate: Candidate, config: StateAwareFusionConfig) -> float:
    """Detector evidence without any X1-selected/X1-anchor preference.

    X3.3 uses this only for the release-rooted flight bootstrap. The bootstrap
    may consume X1's *candidate pool* as a convenient normalized observation
    interface, but it must not inherit X1's identity decision as evidence.
    """
    bidirectional = (candidate.forward_support + candidate.backward_support) / 2.0
    source_consensus = 1.0 - exp(-max(0, len(candidate.sources) - 1))
    return (
        config.detector_weight * candidate.detector_score
        + config.bidirectional_weight * bidirectional
        + config.source_consensus_weight * source_consensus
        + config.raw_confidence_weight * candidate.raw_confidence
    )


def _short_scale(a: Candidate | None, b: Candidate | None, fallback: float = 20.0) -> float:
    sizes = [item.short_side for item in (a, b) if item is not None and item.short_side is not None and item.short_side > 0]
    return max(float(np.mean(sizes)) if sizes else fallback, 1.0)


def _motion_score(hypothesis: _Hypothesis, candidate: Candidate, config: StateAwareFusionConfig, state: ShotState) -> float:
    previous = hypothesis.last_observation
    if previous is None:
        return 0.55
    gap = max(1, candidate.frame_index - previous.frame_index)
    scale = _short_scale(previous, candidate)
    if hypothesis.previous_observation is None:
        displacement = hypot(candidate.center_x - previous.center_x, candidate.center_y - previous.center_y)
        residual_norm = displacement / (scale * config.first_step_motion_scale_short_sides * gap)
    else:
        older = hypothesis.previous_observation
        previous_gap = max(1, previous.frame_index - older.frame_index)
        vx = (previous.center_x - older.center_x) / previous_gap
        vy = (previous.center_y - older.center_y) / previous_gap
        predicted_x = previous.center_x + vx * gap
        predicted_y = previous.center_y + vy * gap
        residual = hypot(candidate.center_x - predicted_x, candidate.center_y - predicted_y)
        residual_norm = residual / (scale * config.predicted_motion_scale_short_sides * max(np.sqrt(gap), 1.0))
    score = exp(-0.5 * residual_norm**2)
    return float(max(0.0, min(1.0, score)))


def _size_score(previous: Candidate | None, candidate: Candidate, config: StateAwareFusionConfig) -> float:
    if previous is None or previous.short_side is None or candidate.short_side is None:
        return 0.5
    ratio = max(candidate.short_side, 1e-6) / max(previous.short_side, 1e-6)
    return float(exp(-abs(log(ratio)) / max(config.size_log_scale, 1e-6)))


def _hand_score(candidate: Candidate, wrist: tuple[float, float] | None, config: StateAwareFusionConfig) -> float | None:
    if wrist is None:
        return None
    diameter = max(candidate.short_side or 20.0, 1.0)
    distance_diameters = hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / diameter
    return float(exp(-distance_diameters / max(config.hand_distance_scale_diameters, 1e-6)))


def _separation_score(
    hypothesis: _Hypothesis,
    candidate: Candidate,
    wrist: tuple[float, float] | None,
    config: StateAwareFusionConfig,
) -> float | None:
    previous = hypothesis.last_observation
    previous_wrist = hypothesis.last_wrist
    if wrist is None or previous is None or previous_wrist is None:
        return None
    current_scale = max(candidate.short_side or previous.short_side or 20.0, 1.0)
    current_distance = hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / current_scale
    previous_scale = max(previous.short_side or candidate.short_side or 20.0, 1.0)
    previous_distance = hypot(previous.center_x - previous_wrist[0], previous.center_y - previous_wrist[1]) / previous_scale
    growth = current_distance - previous_distance
    growth_score = 1.0 / (1.0 + exp(-growth / max(config.separating_distance_growth_scale, 1e-6)))

    ball_dx = candidate.center_x - previous.center_x
    ball_dy = candidate.center_y - previous.center_y
    wrist_dx = wrist[0] - previous_wrist[0]
    wrist_dy = wrist[1] - previous_wrist[1]
    relative_speed = hypot(ball_dx - wrist_dx, ball_dy - wrist_dy) / current_scale
    relative_score = 1.0 - exp(-max(relative_speed, 0.0) / 0.25)
    return float(0.62 * growth_score + 0.38 * relative_score)


def _hard_reachable(previous: Candidate | None, candidate: Candidate, config: StateAwareFusionConfig) -> bool:
    """Hard identity feasibility gate inherited from X1 V0.1.

    The X1 speed envelope is preserved.  X3.1 adds one apparent ball diameter
    as an explicit localization/scale uncertainty allowance, then rejects the
    edge outright.  Long-term path reward can never compensate for a rejected
    edge.
    """
    if previous is None:
        return True
    gap = max(1, abs(candidate.frame_index - previous.frame_index))
    displacement = hypot(candidate.center_x - previous.center_x, candidate.center_y - previous.center_y)
    if previous.timestamp is not None and candidate.timestamp is not None and abs(candidate.timestamp - previous.timestamp) > 1e-9:
        dt = abs(candidate.timestamp - previous.timestamp)
    else:
        dt = gap / max(config.fallback_fps_for_gate, 1e-6)
    sizes = [value for value in (previous.short_side, candidate.short_side) if value is not None and value > 0]
    if sizes:
        scale = max(float(np.mean(sizes)), 1.0)
        limit = config.max_speed_short_sides_per_second * scale * dt
        limit += config.localization_uncertainty_short_sides * max(sizes)
    else:
        limit = config.point_speed_gate_px_per_second * dt
    return displacement <= limit


def _strong_direct(candidate: Candidate, config: StateAwareFusionConfig) -> bool:
    return (
        candidate.raw_confidence >= config.override_anchor_raw_confidence
        and candidate.detector_score >= config.override_anchor_detector_score
        and len(candidate.sources) >= config.override_anchor_min_sources
    )


def _supportive_direct(candidate: Candidate, config: StateAwareFusionConfig) -> bool:
    return (
        candidate.raw_confidence >= config.override_support_raw_confidence
        and len(candidate.sources) >= config.override_support_min_sources
    )


def _override_frame_confirmations(
    choices: list[Candidate | None],
    config: StateAwareFusionConfig,
) -> list[str | None]:
    """Confirm override evidence locally instead of blessing an entire segment.

    X3.1 confirmed every frame in a contiguous divergence segment when *any*
    frame in that segment contained one strong multi-eye alternative. That
    allowed a short correct alternative to drag a long weak tail onto a stable
    distractor. X3.2 keeps single-frame strong corrections, while weaker direct
    evidence is accepted only inside its own consecutive supportive run.
    """
    confirmations: list[str | None] = [None] * len(choices)
    for index, candidate in enumerate(choices):
        if candidate is not None and _strong_direct(candidate, config):
            confirmations[index] = "STRONG_DIRECT"

    index = 0
    while index < len(choices):
        candidate = choices[index]
        if candidate is None or not _supportive_direct(candidate, config):
            index += 1
            continue
        end = index
        while end + 1 < len(choices):
            nxt = choices[end + 1]
            cur = choices[end]
            if (
                nxt is None
                or cur is None
                or not _supportive_direct(nxt, config)
                or nxt.frame_index != cur.frame_index + 1
            ):
                break
            end += 1
        if end - index + 1 >= config.override_support_min_consecutive_frames:
            for pos in range(index, end + 1):
                if confirmations[pos] is None:
                    confirmations[pos] = "MULTIFRAME_DIRECT"
        index = end + 1
    return confirmations


def _independent_physics_confirmation(
    chosen: Candidate | None,
    x1_item: dict[str, Any],
    state: ShotState,
    physics_prior: dict[str, Any] | None,
    config: StateAwareFusionConfig,
    timestamp: float | None,
) -> str | None:
    """Allow weak *observed* flight evidence to bridge a bad X1 fallback.

    X3.3 could independently bootstrap the correct flight prior, yet still
    rejected a real single-eye/low-confidence candidate solely because it did
    not meet the generic multi-eye override confirmation rule. In FREE_FLIGHT
    that caused the final emitter to fall back to an X1 observation that was
    less consistent with the independent prior.

    X3.4 keeps physics as a judge, never a generator: it may confirm only an
    existing observed candidate from the beam, and only when that candidate is
    strictly more consistent with an independently bootstrapped flight than the
    X1 fallback at the same frame.
    """
    if chosen is None:
        return None
    if state not in {ShotState.FREE_FLIGHT, ShotState.NEAR_RIM}:
        return None
    if physics_prior is None or physics_prior.get("support_source") != "INDEPENDENT_HUMAN_BALL_BOOTSTRAP":
        return None
    x1_candidate = _candidate_from_x1_item(chosen.frame_index, x1_item, timestamp)
    if x1_candidate is None:
        return None
    chosen_physics = _physics_score(chosen, physics_prior, config)
    x1_physics = _physics_score(x1_candidate, physics_prior, config)
    if chosen_physics > x1_physics:
        return "INDEPENDENT_PHYSICS_DIRECT"
    return None


_ACCEPTED_OVERRIDE_STATUSES = {
    "STRONG_DIRECT",
    "MULTIFRAME_DIRECT",
    "INDEPENDENT_PHYSICS_DIRECT",
    "TEMPORAL_PHYSICS_BRIDGE",
    "TEMPORAL_INTERPOLATED_FLIGHT_BRIDGE",
    "RELEASE_EPOCH_CONTINUITY_BRIDGE",
}



def _bridge_release_epoch_prefix(
    segment_frames: list[int],
    segment_choices: list[Candidate | None],
    override_status: dict[int, str | None],
    states: dict[int, ShotState],
    wrists: dict[int, tuple[float, float]],
    selected_x1: dict[int, dict[str, Any]],
    timestamps: dict[int, float],
    x2_payload: dict[str, Any],
    config: StateAwareFusionConfig,
) -> None:
    """Confirm a short release-epoch prefix from contact-to-flight continuity.

    A failure can begin exactly one frame after the last Human-Ball contact:
    X3's beam follows a wrist-consistent ball candidate, but the generic
    detector confirmation is weak for one/two separating frames. Falling back
    to X1 there can visibly jump to an unrelated object immediately before an
    otherwise confirmed release trajectory.

    This bridge is deliberately narrow. It starts only at last_contact + 1,
    spans at most the existing short-gap allowance, requires every gap frame to
    be SEPARATING, requires an accepted observed X3 endpoint on the right, and
    requires a hard-reachable candidate chain from the last-contact X1 point.
    Each bridge candidate must also be more wrist-consistent than the X1
    fallback at the same frame. No missing point is synthesized here.
    """
    if not segment_frames:
        return
    human_ball = x2_payload.get("human_ball_release") or {}
    last_contact = (human_ball.get("supporting_evidence") or {}).get("last_likely_contact_frame")
    strict_release = (human_ball.get("strict_release") or {}).get("frame")
    if last_contact is None or strict_release is None:
        return
    last_contact = int(last_contact)
    strict_release = int(strict_release)
    if segment_frames[0] != last_contact + 1:
        return

    end = 0
    while end < len(segment_frames) and override_status.get(segment_frames[end]) == "REJECTED_UNCONFIRMED":
        end += 1
    gap_len = end
    if gap_len <= 0 or gap_len > config.max_missing_gap_frames or end >= len(segment_frames):
        return

    gap_frames = segment_frames[:end]
    gap_choices = segment_choices[:end]
    right_frame = segment_frames[end]
    right_choice = segment_choices[end]
    if override_status.get(right_frame) not in _ACCEPTED_OVERRIDE_STATUSES or right_choice is None:
        return
    if any(frame > strict_release for frame in gap_frames):
        return
    if any(states.get(frame) != ShotState.SEPARATING for frame in gap_frames):
        return
    if any(choice is None for choice in gap_choices):
        return

    left_item = selected_x1.get(last_contact) or {}
    left_choice = _candidate_from_x1_item(last_contact, left_item, timestamps.get(last_contact))
    if left_choice is None:
        return
    chain = [left_choice, *[choice for choice in gap_choices if choice is not None], right_choice]
    if not all(_hard_reachable(a, b, config) for a, b in zip(chain, chain[1:])):
        return

    for frame, choice in zip(gap_frames, gap_choices):
        assert choice is not None
        wrist = wrists.get(frame)
        if wrist is None:
            return
        x1_candidate = _candidate_from_x1_item(frame, selected_x1.get(frame) or {}, timestamps.get(frame))
        if x1_candidate is None:
            return
        chosen_hand = _hand_score(choice, wrist, config)
        x1_hand = _hand_score(x1_candidate, wrist, config)
        if chosen_hand is None or x1_hand is None or chosen_hand <= x1_hand:
            return

    for frame in gap_frames:
        override_status[frame] = "RELEASE_EPOCH_CONTINUITY_BRIDGE"

def _bridge_short_rejected_flight_gaps(
    segment_frames: list[int],
    segment_choices: list[Candidate | None],
    override_status: dict[int, str | None],
    states: dict[int, ShotState],
    physics_prior: dict[str, Any] | None,
    selected_x1: dict[int, dict[str, Any]],
    timestamps: dict[int, float],
    config: StateAwareFusionConfig,
) -> dict[int, dict[str, float | int | None]]:
    """Bridge short observed-candidate holes between confirmed flight overrides.

    X3.5 handled short holes only when the winning beam still contained an
    observed candidate. X3.6 also handles a fully missing one/two-frame beam
    run by emitting an explicitly interpolated point between confirmed flight
    overrides. Interpolation is never promoted to direct detector evidence.
    """
    interpolated: dict[int, dict[str, float | int | None]] = {}
    if physics_prior is None or physics_prior.get("support_source") != "INDEPENDENT_HUMAN_BALL_BOOTSTRAP":
        return interpolated

    index = 0
    while index < len(segment_frames):
        frame = segment_frames[index]
        if override_status.get(frame) != "REJECTED_UNCONFIRMED":
            index += 1
            continue
        end = index
        while (
            end + 1 < len(segment_frames)
            and override_status.get(segment_frames[end + 1]) == "REJECTED_UNCONFIRMED"
        ):
            end += 1

        gap_len = end - index + 1
        left = index - 1
        right = end + 1
        if (
            gap_len <= config.max_missing_gap_frames
            and left >= 0
            and right < len(segment_frames)
            and override_status.get(segment_frames[left]) in _ACCEPTED_OVERRIDE_STATUSES
            and override_status.get(segment_frames[right]) in _ACCEPTED_OVERRIDE_STATUSES
        ):
            left_choice = segment_choices[left]
            right_choice = segment_choices[right]
            gap_choices = segment_choices[index : end + 1]
            gap_frames = segment_frames[index : end + 1]
            if (
                left_choice is not None
                and right_choice is not None
                and all(states.get(gap_frame) in {ShotState.FREE_FLIGHT, ShotState.NEAR_RIM} for gap_frame in gap_frames)
            ):
                if all(choice is not None for choice in gap_choices):
                    chain = [left_choice, *gap_choices, right_choice]
                    reachable = all(_hard_reachable(a, b, config) for a, b in zip(chain, chain[1:]))
                    if reachable:
                        bridge_better = True
                        span = max(1, right - left)
                        for pos in range(index, end + 1):
                            choice = segment_choices[pos]
                            assert choice is not None
                            alpha = (pos - left) / span
                            expected_x = left_choice.center_x + alpha * (right_choice.center_x - left_choice.center_x)
                            expected_y = left_choice.center_y + alpha * (right_choice.center_y - left_choice.center_y)
                            chosen_residual = hypot(choice.center_x - expected_x, choice.center_y - expected_y)

                            x1_candidate = _candidate_from_x1_item(
                                segment_frames[pos],
                                selected_x1.get(segment_frames[pos]) or {},
                                timestamps.get(segment_frames[pos]),
                            )
                            if x1_candidate is None:
                                x1_residual = float("inf")
                            else:
                                x1_residual = hypot(
                                    x1_candidate.center_x - expected_x,
                                    x1_candidate.center_y - expected_y,
                                )
                            scale_values = [
                                value
                                for value in (left_choice.short_side, choice.short_side, right_choice.short_side)
                                if value is not None and value > 0
                            ]
                            scale = max(float(np.mean(scale_values)) if scale_values else 20.0, 1.0)
                            local_limit = config.physics_residual_scale_short_sides * scale
                            if not (chosen_residual <= local_limit and chosen_residual < x1_residual):
                                bridge_better = False
                                break

                        if bridge_better:
                            for gap_frame in gap_frames:
                                override_status[gap_frame] = "TEMPORAL_PHYSICS_BRIDGE"

                elif all(choice is None for choice in gap_choices) and _hard_reachable(left_choice, right_choice, config):
                    # The winning beam can explicitly carry a short missing run.
                    # When confirmed true-ball observations exist on both sides,
                    # preserve continuity with an explicitly INTERPOLATED point
                    # instead of falling back to a known-worse X1 identity.
                    span = max(1, right - left)
                    candidate_points: dict[int, dict[str, float | int | None]] = {}
                    bridge_better = True
                    for pos in range(index, end + 1):
                        gap_frame = segment_frames[pos]
                        alpha = (pos - left) / span
                        expected_x = left_choice.center_x + alpha * (right_choice.center_x - left_choice.center_x)
                        expected_y = left_choice.center_y + alpha * (right_choice.center_y - left_choice.center_y)
                        expected_size = None
                        if left_choice.short_side is not None and right_choice.short_side is not None:
                            expected_size = left_choice.short_side + alpha * (right_choice.short_side - left_choice.short_side)

                        timestamp = timestamps.get(gap_frame)
                        bridge_candidate = Candidate(
                            frame_index=gap_frame,
                            timestamp=timestamp,
                            observation_id=f"x3-interp:{gap_frame}",
                            center_x=float(expected_x),
                            center_y=float(expected_y),
                            short_side=(float(expected_size) if expected_size is not None else None),
                            raw_confidence=0.0,
                            detector_score=0.0,
                            sources=(),
                            forward_support=0.0,
                            backward_support=0.0,
                        )
                        x1_candidate = _candidate_from_x1_item(
                            gap_frame,
                            selected_x1.get(gap_frame) or {},
                            timestamp,
                        )
                        bridge_physics = _physics_score(bridge_candidate, physics_prior, config)
                        x1_physics = _physics_score(x1_candidate, physics_prior, config) if x1_candidate is not None else 0.0
                        if bridge_physics <= x1_physics:
                            bridge_better = False
                            break
                        candidate_points[gap_frame] = {
                            "center_x_px": float(expected_x),
                            "center_y_px": float(expected_y),
                            "apparent_short_side_px": (float(expected_size) if expected_size is not None else None),
                            "alpha": float(alpha),
                            "left_frame": int(segment_frames[left]),
                            "right_frame": int(segment_frames[right]),
                        }

                    if bridge_better:
                        for gap_frame, point in candidate_points.items():
                            override_status[gap_frame] = "TEMPORAL_INTERPOLATED_FLIGHT_BRIDGE"
                            interpolated[gap_frame] = point

        index = end + 1

    return interpolated


def _fit_candidate_physics_prior(
    points: list[Candidate],
    config: StateAwareFusionConfig,
    *,
    support_source: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Fit the same image-space judge from explicit candidate observations."""
    points = [
        point
        for point in points
        if point.timestamp is not None
        and point.center_x is not None
        and point.center_y is not None
    ]
    points.sort(key=lambda point: float(point.timestamp))
    if len(points) < config.physics_prior_min_points:
        return None

    start_time = float(points[0].timestamp)
    points = [
        point
        for point in points
        if float(point.timestamp) - start_time <= config.physics_prior_max_seconds
    ]
    if len(points) < config.physics_prior_min_points:
        return None

    times = np.asarray([float(point.timestamp) - start_time for point in points], dtype=float)
    xs = np.asarray([float(point.center_x) for point in points], dtype=float)
    ys = np.asarray([float(point.center_y) for point in points], dtype=float)
    sizes = np.asarray([float(point.short_side or 20.0) for point in points], dtype=float)

    mask = np.ones(len(points), dtype=bool)
    coeff_x = coeff_y = None
    for _ in range(2):
        if int(np.sum(mask)) < config.physics_prior_min_points:
            break
        degree = 2 if int(np.sum(mask)) >= 5 else 1
        coeff_x = np.polyfit(times[mask], xs[mask], degree)
        coeff_y = np.polyfit(times[mask], ys[mask], degree)
        pred_x = np.polyval(coeff_x, times)
        pred_y = np.polyval(coeff_y, times)
        residual = np.hypot(xs - pred_x, ys - pred_y) / np.maximum(sizes, 1.0)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        threshold = max(1.5, median + 3.0 * max(mad, 0.15))
        mask = residual <= threshold

    if coeff_x is None or coeff_y is None or int(np.sum(mask)) < config.physics_prior_min_points:
        return None

    result: dict[str, Any] = {
        "start_time": start_time,
        "coeff_x": coeff_x,
        "coeff_y": coeff_y,
        "median_short_side": float(np.median(sizes[mask])),
        "support_frames": [points[index].frame_index for index in range(len(points)) if mask[index]],
        "support_count": int(np.sum(mask)),
        "support_source": support_source,
    }
    if extra:
        result.update(extra)
    return result


def _bootstrap_increment(
    hypothesis: _Hypothesis,
    candidate: Candidate,
    state: ShotState,
    wrist: tuple[float, float] | None,
    config: StateAwareFusionConfig,
) -> float:
    """Release-rooted score with no X1 identity bonus and no physics self-prior."""
    base = _independent_base_score(candidate, config)
    motion = _motion_score(hypothesis, candidate, config, state)
    size = _size_score(hypothesis.last_observation, candidate, config)
    hand = _hand_score(candidate, wrist, config)
    separation = _separation_score(hypothesis, candidate, wrist, config)

    if state == ShotState.HAND_COUPLED:
        score = base + config.motion_weight_hand * motion + config.size_weight * size
        if hand is not None:
            score += config.hand_evidence_weight * hand
    elif state == ShotState.SEPARATING:
        score = base + config.motion_weight_separating * motion + config.size_weight * size
        if separation is not None:
            score += config.separating_evidence_weight * separation
    else:
        # Once free flight begins, hand proximity stops being attractive. Motion
        # continuity plus direct multi-eye detector evidence carries the seed.
        score = base + config.motion_weight_free * motion + config.size_weight * size
    return float(score)


def _fit_independent_flight_prior(
    candidates: dict[int, list[Candidate]],
    states: dict[int, ShotState],
    wrists: dict[int, tuple[float, float]],
    x2_payload: dict[str, Any],
    config: StateAwareFusionConfig,
) -> dict[str, Any] | None:
    """Bootstrap a flight judge without trusting X1/X2 flight identity.

    The anchor comes from the Human-Ball contact epoch. From that anchor through
    the earliest post-release frames we run a short candidate-only beam using
    detector consensus, hand/separation semantics and motion continuity. X1's
    selected identity and X2 TrustedFlight are deliberately excluded. Only the
    earliest decoder-supported direct post-release observations are then used to
    fit the image-space quadratic judge.
    """
    human_ball = x2_payload.get("human_ball_release") or {}
    last_contact = (human_ball.get("supporting_evidence") or {}).get("last_likely_contact_frame")
    strict_release = (human_ball.get("strict_release") or {}).get("frame")
    if last_contact is None or strict_release is None:
        return None
    last_contact = int(last_contact)
    strict_release = int(strict_release)
    if last_contact > strict_release:
        return None

    usable_post_frames = [
        frame
        for frame in sorted(candidates)
        if frame > strict_release
        and any(_supportive_direct(candidate, config) for candidate in candidates.get(frame, []))
    ]
    if len(usable_post_frames) < config.physics_prior_min_points:
        return None
    seed_end = usable_post_frames[config.physics_prior_min_points - 1]
    seed_frames = [
        frame for frame in sorted(candidates)
        if last_contact <= frame <= seed_end
    ]
    if not seed_frames:
        return None

    beam = [_Hypothesis(score=0.0, path=[])]
    for frame in seed_frames:
        state = states.get(frame, ShotState.PRE_RELEASE_UNKNOWN)
        wrist = wrists.get(frame)
        frame_candidates = [
            candidate for candidate in candidates.get(frame, [])
            if _supportive_direct(candidate, config)
        ]
        expanded: list[_Hypothesis] = []
        for hypothesis in beam:
            for candidate in frame_candidates:
                if not _hard_reachable(hypothesis.last_observation, candidate, config):
                    continue
                new_hypothesis = _copy_hypothesis(hypothesis)
                new_hypothesis.score += _bootstrap_increment(
                    hypothesis, candidate, state, wrist, config
                )
                new_hypothesis.path.append(candidate)
                new_hypothesis.previous_observation = new_hypothesis.last_observation
                new_hypothesis.last_observation = candidate
                new_hypothesis.previous_wrist = new_hypothesis.last_wrist
                new_hypothesis.last_wrist = wrist
                new_hypothesis.missing_run = 0
                expanded.append(new_hypothesis)

            if hypothesis.missing_run < config.max_missing_gap_frames:
                missing = _copy_hypothesis(hypothesis)
                missing.score -= config.missing_penalty * (1.0 + 0.35 * hypothesis.missing_run)
                missing.path.append(None)
                missing.missing_run += 1
                missing.previous_wrist = missing.last_wrist
                missing.last_wrist = wrist
                expanded.append(missing)

        if not expanded:
            return None
        expanded.sort(key=lambda item: item.score, reverse=True)
        deduped: list[_Hypothesis] = []
        seen: set[tuple[str | None, str | None, int]] = set()
        for hypothesis in expanded:
            last_id = hypothesis.last_observation.observation_id if hypothesis.last_observation else None
            prev_id = hypothesis.previous_observation.observation_id if hypothesis.previous_observation else None
            key = (last_id, prev_id, hypothesis.missing_run)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(hypothesis)
            if len(deduped) >= config.beam_width:
                break
        beam = deduped

    beam.sort(key=lambda item: item.score, reverse=True)
    best = beam[0]
    support = [
        candidate
        for candidate in best.path
        if candidate is not None
        and candidate.frame_index > strict_release
        and _supportive_direct(candidate, config)
    ]
    if len(support) < config.physics_prior_min_points:
        return None
    support = support[: config.physics_prior_min_points]
    return _fit_candidate_physics_prior(
        support,
        config,
        support_source="INDEPENDENT_HUMAN_BALL_BOOTSTRAP",
        extra={
            "bootstrap_anchor_frame": last_contact,
            "bootstrap_seed_end_frame": seed_end,
            "bootstrap_path_score": float(best.score),
            "bootstrap_support_observation_ids": [candidate.observation_id for candidate in support],
        },
    )


def _fit_physics_prior(
    x1_payload: dict[str, Any],
    x2_payload: dict[str, Any],
    strict_release_frame: int | None,
    config: StateAwareFusionConfig,
) -> dict[str, Any] | None:
    """Fit an image-space flight prior from already-qualified direct evidence.

    Prefer X2 TrustedFlight because it is explicitly a continuous, post-release,
    direct-observation window. X3.1 required X1 strong anchors inside that window,
    which can make physics unavailable exactly when low-confidence direct tracking
    most needs a trajectory judge. Strong X1 anchors remain a fallback only.
    """
    if strict_release_frame is None:
        return None
    track = list(x1_payload.get("track") or [])
    by_frame = {int(item["frame_index"]): item for item in track}

    trusted = x2_payload.get("trusted_flight") or {}
    trusted_frames = [int(frame) for frame in (trusted.get("frames") or [])]
    support_source = None
    post: list[dict[str, Any]] = []
    if trusted.get("status") == "AVAILABLE" and trusted_frames:
        post = [
            by_frame[frame]
            for frame in trusted_frames
            if frame in by_frame
            and frame > int(strict_release_frame)
            and by_frame[frame].get("timestamp") is not None
            and by_frame[frame].get("center_x_px") is not None
            and by_frame[frame].get("center_y_px") is not None
        ]
        if len(post) >= config.physics_prior_min_points:
            support_source = "X2_TRUSTED_FLIGHT"
        else:
            post = []

    if not post:
        post = [
            item
            for item in track
            if int(item["frame_index"]) > int(strict_release_frame)
            and bool(item.get("is_strong_anchor"))
            and item.get("timestamp") is not None
            and item.get("center_x_px") is not None
            and item.get("center_y_px") is not None
        ]
        support_source = "X1_STRONG_ANCHORS_FALLBACK"

    if not post:
        return None
    post.sort(key=lambda item: float(item["timestamp"]))
    start_time = float(post[0]["timestamp"])
    post = [item for item in post if float(item["timestamp"]) - start_time <= config.physics_prior_max_seconds]
    if len(post) < config.physics_prior_min_points:
        return None

    times = np.asarray([float(item["timestamp"]) - start_time for item in post], dtype=float)
    xs = np.asarray([float(item["center_x_px"]) for item in post], dtype=float)
    ys = np.asarray([float(item["center_y_px"]) for item in post], dtype=float)
    sizes = np.asarray([float(item.get("apparent_short_side_px") or 20.0) for item in post], dtype=float)

    # Robust two-pass quadratic fit. This remains a candidate judge in image
    # space; it does not synthesize observations or claim metric gravity.
    mask = np.ones(len(post), dtype=bool)
    coeff_x = coeff_y = None
    for _ in range(2):
        if int(np.sum(mask)) < config.physics_prior_min_points:
            break
        degree = 2 if int(np.sum(mask)) >= 5 else 1
        coeff_x = np.polyfit(times[mask], xs[mask], degree)
        coeff_y = np.polyfit(times[mask], ys[mask], degree)
        pred_x = np.polyval(coeff_x, times)
        pred_y = np.polyval(coeff_y, times)
        residual = np.hypot(xs - pred_x, ys - pred_y) / np.maximum(sizes, 1.0)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        threshold = max(1.5, median + 3.0 * max(mad, 0.15))
        mask = residual <= threshold
    if coeff_x is None or coeff_y is None or int(np.sum(mask)) < config.physics_prior_min_points:
        return None
    return {
        "start_time": start_time,
        "coeff_x": coeff_x,
        "coeff_y": coeff_y,
        "median_short_side": float(np.median(sizes[mask])),
        "support_frames": [int(post[index]["frame_index"]) for index in range(len(post)) if mask[index]],
        "support_count": int(np.sum(mask)),
        "support_source": support_source,
    }


def _physics_score(candidate: Candidate, prior: dict[str, Any] | None, config: StateAwareFusionConfig) -> float:
    if prior is None or candidate.timestamp is None:
        return 0.5
    t = float(candidate.timestamp) - float(prior["start_time"])
    predicted_x = float(np.polyval(prior["coeff_x"], t))
    predicted_y = float(np.polyval(prior["coeff_y"], t))
    residual = hypot(candidate.center_x - predicted_x, candidate.center_y - predicted_y)
    scale = max(candidate.short_side or prior["median_short_side"], prior["median_short_side"], 1.0)
    normalized = residual / (scale * max(config.physics_residual_scale_short_sides, 1e-6))
    return float(exp(-0.5 * normalized**2))


def _candidate_from_x1_item(frame: int, item: dict[str, Any], timestamp: float | None) -> Candidate | None:
    if item.get("center_x_px") is None or item.get("center_y_px") is None:
        return None
    return Candidate(
        frame_index=frame,
        timestamp=(float(item["timestamp"]) if item.get("timestamp") is not None else timestamp),
        observation_id=str(item.get("observation_id") or f"x1:{frame}"),
        center_x=float(item["center_x_px"]),
        center_y=float(item["center_y_px"]),
        short_side=(float(item["apparent_short_side_px"]) if item.get("apparent_short_side_px") is not None else None),
        raw_confidence=_clip01(item.get("raw_confidence")),
        detector_score=_clip01(item.get("detector_score")),
        sources=tuple(item.get("sources") or []),
        forward_support=0.0,
        backward_support=0.0,
        is_x1_selected=True,
        is_x1_anchor=bool(item.get("is_strong_anchor")),
    )


def _free_flight_override_guard(
    chosen: Candidate | None,
    x1_item: dict[str, Any],
    state: ShotState,
    wrist: tuple[float, float] | None,
    physics_prior: dict[str, Any] | None,
    config: StateAwareFusionConfig,
    timestamp: float | None,
) -> str | None:
    """Return a rejection reason when a post-release override weakens semantics.

    X3 is a refinement of X1. Once Human-Ball declares FREE_FLIGHT, a candidate
    that is *more hand-coupled* than the X1 observation is not allowed to replace
    X1. Likewise, when a TrustedFlight-rooted physics prior exists, an alternative
    may not be less trajectory-consistent than X1. These are relative safety
    invariants, not clip-specific numeric thresholds.
    """
    if state not in {ShotState.FREE_FLIGHT, ShotState.NEAR_RIM}:
        return None
    if chosen is None:
        return "REJECTED_FREE_FLIGHT_MISSING_OVERRIDE"
    x1_candidate = _candidate_from_x1_item(chosen.frame_index, x1_item, timestamp)
    if x1_candidate is None:
        return None

    # When the prior is independently bootstrapped from Human-Ball release, it
    # is the non-self-referential judge. X1-relative hand proximity must not veto
    # a candidate that is at least as consistent with that independent flight.
    if physics_prior is not None and physics_prior.get("support_source") == "INDEPENDENT_HUMAN_BALL_BOOTSTRAP":
        chosen_physics = _physics_score(chosen, physics_prior, config)
        x1_physics = _physics_score(x1_candidate, physics_prior, config)
        if chosen_physics < x1_physics:
            return "REJECTED_FREE_FLIGHT_INDEPENDENT_PHYSICS"
        return None

    if wrist is not None:
        chosen_hand = _hand_score(chosen, wrist, config)
        x1_hand = _hand_score(x1_candidate, wrist, config)
        if chosen_hand is not None and x1_hand is not None and chosen_hand > x1_hand:
            return "REJECTED_FREE_FLIGHT_HAND_TETHER"

    if physics_prior is not None:
        chosen_physics = _physics_score(chosen, physics_prior, config)
        x1_physics = _physics_score(x1_candidate, physics_prior, config)
        if chosen_physics < x1_physics:
            return "REJECTED_FREE_FLIGHT_PHYSICS"
    return None


def _near_rim_score(candidate: Candidate, rim: tuple[float, float] | None, config: StateAwareFusionConfig) -> float:
    if rim is None:
        return 0.5
    diameter = max(candidate.short_side or 20.0, 1.0)
    distance = hypot(candidate.center_x - rim[0], candidate.center_y - rim[1]) / diameter
    return float(exp(-distance / max(config.near_rim_activation_radius_diameters, 1e-6)))


def _candidate_increment(
    hypothesis: _Hypothesis,
    candidate: Candidate,
    state: ShotState,
    wrist: tuple[float, float] | None,
    rim: tuple[float, float] | None,
    physics_prior: dict[str, Any] | None,
    config: StateAwareFusionConfig,
) -> tuple[float, dict[str, float | None]]:
    base = _base_score(candidate, config)
    motion = _motion_score(hypothesis, candidate, config, state)
    size = _size_score(hypothesis.last_observation, candidate, config)
    hand = _hand_score(candidate, wrist, config)
    separation = _separation_score(hypothesis, candidate, wrist, config)
    physics = _physics_score(candidate, physics_prior, config)
    near_rim = _near_rim_score(candidate, rim, config)

    if state == ShotState.PRE_RELEASE_UNKNOWN:
        score = base + config.motion_weight_hand * motion + config.size_weight * size
    elif state == ShotState.HAND_COUPLED:
        score = base + config.motion_weight_hand * motion + config.size_weight * size
        if hand is not None:
            score += config.hand_evidence_weight * hand
    elif state == ShotState.SEPARATING:
        score = base + config.motion_weight_separating * motion + config.size_weight * size
        if separation is not None:
            score += config.separating_evidence_weight * separation
        if hand is not None:
            score += 0.10 * hand
    elif state == ShotState.NEAR_RIM:
        score = base + config.motion_weight_free * motion + config.size_weight * size + config.free_flight_physics_weight * physics + 0.16 * near_rim
    else:
        score = base + config.motion_weight_free * motion + config.size_weight * size + config.free_flight_physics_weight * physics

    reacquisition = hypothesis.missing_run > 0
    if reacquisition:
        if state in {ShotState.FREE_FLIGHT, ShotState.NEAR_RIM}:
            semantic_support = physics
        elif state == ShotState.HAND_COUPLED and hand is not None:
            semantic_support = hand
        elif state == ShotState.SEPARATING and separation is not None:
            semantic_support = separation
        else:
            semantic_support = motion
        support = max(motion, semantic_support)
        score += config.reacquisition_bonus * support

    return score, {
        "base": base,
        "motion": motion,
        "size": size,
        "hand": hand,
        "separation": separation,
        "physics": physics,
        "near_rim": near_rim,
        "hard_reachable": 1.0,
        "reacquisition": 1.0 if reacquisition else 0.0,
    }


def _copy_hypothesis(hypothesis: _Hypothesis) -> _Hypothesis:
    return _Hypothesis(
        score=hypothesis.score,
        path=list(hypothesis.path),
        missing_run=hypothesis.missing_run,
        last_observation=hypothesis.last_observation,
        previous_observation=hypothesis.previous_observation,
        last_wrist=hypothesis.last_wrist,
        previous_wrist=hypothesis.previous_wrist,
        reacquisition_frames=list(hypothesis.reacquisition_frames or []),
    )


def _activate_near_rim_states(
    states: dict[int, ShotState],
    candidates: dict[int, list[Candidate]],
    rim_by_frame: dict[int, tuple[float, float]],
    config: StateAwareFusionConfig,
) -> dict[int, ShotState]:
    if not rim_by_frame:
        return states
    output = dict(states)
    activated = False
    for frame in sorted(states):
        if states[frame] != ShotState.FREE_FLIGHT:
            continue
        rim = rim_by_frame.get(frame)
        if rim is None:
            continue
        if any(
            hypot(candidate.center_x - rim[0], candidate.center_y - rim[1])
            / max(candidate.short_side or 20.0, 1.0)
            <= config.near_rim_activation_radius_diameters
            for candidate in candidates.get(frame, [])
        ):
            activated = True
        if activated:
            output[frame] = ShotState.NEAR_RIM
    return output


def _x1_fallback_item(
    frame: int,
    state: ShotState,
    x1_item: dict[str, Any],
    timestamp: float | None,
    *,
    reason: str,
) -> dict[str, Any]:
    observation_type = str(x1_item.get("observation_type") or "MISSING")
    ambiguous = observation_type == "AMBIGUOUS"
    return {
        "frame_index": frame,
        "timestamp": x1_item.get("timestamp", timestamp),
        "state": state.value,
        "observation_type": observation_type,
        "decision_status": "AMBIGUOUS" if ambiguous else "SELECTED",
        "observation_id": x1_item.get("observation_id"),
        "center_x_px": x1_item.get("center_x_px"),
        "center_y_px": x1_item.get("center_y_px"),
        "apparent_short_side_px": x1_item.get("apparent_short_side_px"),
        "raw_confidence": x1_item.get("raw_confidence"),
        "detector_score": x1_item.get("detector_score"),
        "sources": list(x1_item.get("sources") or []),
        "is_x1_selected": True,
        "is_x1_anchor": bool(x1_item.get("is_strong_anchor")),
        "whole_path_margin": None,
        "selection_origin": "X1_SAFETY_FALLBACK",
        "override_confirmation": reason,
        "evidence_components": None,
    }


def run_state_aware_offline_fusion(
    x1_payload: dict[str, Any],
    x2_payload: dict[str, Any],
    config: StateAwareFusionConfig = StateAwareFusionConfig(),
) -> dict[str, Any]:
    """Conservatively refine X1 with state-aware offline multi-hypothesis reasoning.

    V0.6 keeps X3.5 direct-candidate bridging and adds explicit interpolation
    for one/two-frame beam-missing holes inside an already-confirmed flight.
    Interpolated points are provenance-marked and never qualify as direct
    TrustedFlight evidence.
    """
    if x1_payload.get("benchmark_id") != x2_payload.get("benchmark_id"):
        raise ValueError("X1/X2 benchmark mismatch")
    if x1_payload.get("source_video_sha256") != x2_payload.get("source_video_sha256"):
        raise ValueError("X1/X2 source-video mismatch")

    candidates = build_candidates(x1_payload, config)
    if not candidates:
        raise ValueError("X1 diagnostics contain no clustered candidates")
    states = _state_by_frame(x2_payload, x1_payload)
    wrists = _wrist_by_frame(x2_payload)
    rims = _rim_by_frame(x2_payload)
    states = _activate_near_rim_states(states, candidates, rims, config)
    strict_release = ((x2_payload.get("human_ball_release") or {}).get("strict_release") or {}).get("frame")
    physics_prior = _fit_independent_flight_prior(candidates, states, wrists, x2_payload, config)
    selected_x1 = _selected_x1(x1_payload)
    timestamps = _timestamps(x1_payload)

    frames = sorted(candidates)
    beam = [_Hypothesis(score=0.0, path=[])]
    component_cache: dict[tuple[int, str], dict[str, float | None]] = {}
    rejected_edges: set[tuple[str, str]] = set()
    first_frame = frames[0]
    first_x1_id = (selected_x1.get(first_frame) or {}).get("observation_id")

    for frame in frames:
        state = states.get(frame, ShotState.PRE_RELEASE_UNKNOWN)
        wrist = wrists.get(frame)
        rim = rims.get(frame)
        frame_candidates = candidates.get(frame, [])
        # X3 refines an established X1 identity.  When X1 has a direct first
        # observation, root the beam there instead of allowing an unrelated
        # high-confidence object to define a new identity at frame zero.
        if frame == first_frame and first_x1_id is not None:
            seeded = [candidate for candidate in frame_candidates if candidate.observation_id == first_x1_id]
            if seeded:
                frame_candidates = seeded

        expanded: list[_Hypothesis] = []
        for hypothesis in beam:
            for candidate in frame_candidates:
                if not _hard_reachable(hypothesis.last_observation, candidate, config):
                    if hypothesis.last_observation is not None:
                        rejected_edges.add((hypothesis.last_observation.observation_id, candidate.observation_id))
                    continue
                increment, components = _candidate_increment(
                    hypothesis,
                    candidate,
                    state,
                    wrist,
                    rim,
                    physics_prior,
                    config,
                )
                new_hypothesis = _copy_hypothesis(hypothesis)
                was_missing = new_hypothesis.missing_run > 0
                new_hypothesis.score += increment
                new_hypothesis.path.append(candidate)
                new_hypothesis.previous_observation = new_hypothesis.last_observation
                new_hypothesis.last_observation = candidate
                new_hypothesis.previous_wrist = new_hypothesis.last_wrist
                new_hypothesis.last_wrist = wrist
                new_hypothesis.missing_run = 0
                if was_missing:
                    new_hypothesis.reacquisition_frames.append(frame)
                expanded.append(new_hypothesis)
                component_cache[(frame, candidate.observation_id)] = components

            if hypothesis.missing_run < config.max_missing_gap_frames:
                missing = _copy_hypothesis(hypothesis)
                missing.score -= config.missing_penalty * (1.0 + 0.35 * hypothesis.missing_run)
                missing.path.append(None)
                missing.missing_run += 1
                missing.previous_wrist = missing.last_wrist
                missing.last_wrist = wrist
                expanded.append(missing)

        if not expanded:
            raise RuntimeError(f"State-aware beam exhausted at frame {frame}")
        expanded.sort(key=lambda item: item.score, reverse=True)
        deduped: list[_Hypothesis] = []
        seen: set[tuple[str | None, str | None, int]] = set()
        for hypothesis in expanded:
            last_id = hypothesis.last_observation.observation_id if hypothesis.last_observation else None
            prev_id = hypothesis.previous_observation.observation_id if hypothesis.previous_observation else None
            key = (last_id, prev_id, hypothesis.missing_run)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(hypothesis)
            if len(deduped) >= config.beam_width:
                break
        beam = deduped

    beam.sort(key=lambda item: item.score, reverse=True)
    best = beam[0]

    # Recompute evidence components along the actual winning path.  During beam
    # expansion the same (frame, candidate) can be reached from several
    # hypotheses; caching the last expansion would leak the wrong missing/run
    # context into diagnostics.
    best_component_cache: dict[tuple[int, str], dict[str, float | None]] = {}
    replay = _Hypothesis(score=0.0, path=[])
    for frame, chosen in zip(frames, best.path):
        state = states.get(frame, ShotState.PRE_RELEASE_UNKNOWN)
        wrist = wrists.get(frame)
        rim = rims.get(frame)
        if chosen is None:
            replay.path.append(None)
            replay.missing_run += 1
            replay.previous_wrist = replay.last_wrist
            replay.last_wrist = wrist
            continue
        _, components = _candidate_increment(replay, chosen, state, wrist, rim, physics_prior, config)
        best_component_cache[(frame, chosen.observation_id)] = components
        was_missing = replay.missing_run > 0
        replay.path.append(chosen)
        replay.previous_observation = replay.last_observation
        replay.last_observation = chosen
        replay.previous_wrist = replay.last_wrist
        replay.last_wrist = wrist
        replay.missing_run = 0
        if was_missing:
            replay.reacquisition_frames.append(frame)

    per_frame_alternatives: dict[int, dict[str | None, float]] = {frame: {} for frame in frames}
    for hypothesis in beam:
        for frame, chosen in zip(frames, hypothesis.path):
            key = chosen.observation_id if chosen is not None else None
            current = per_frame_alternatives[frame].get(key)
            if current is None or hypothesis.score > current:
                per_frame_alternatives[frame][key] = hypothesis.score

    # Identify proposed X3-vs-X1 divergence segments, then demand direct
    # confirmation before replacing the validated X1 path.  This layer also
    # lets X1 INTERPOLATED/AMBIGUOUS provenance survive when X3 has no strong
    # reason to replace it with a detector observation.
    proposed_changed: list[bool] = []
    for frame, chosen in zip(frames, best.path):
        x1_item = selected_x1.get(frame) or {}
        x1_id = x1_item.get("observation_id")
        if chosen is None:
            proposed_changed.append(str(x1_item.get("observation_type") or "MISSING") != "MISSING")
        else:
            proposed_changed.append(chosen.observation_id != x1_id)

    override_status: dict[int, str | None] = {}
    interpolated_bridge_points: dict[int, dict[str, float | int | None]] = {}
    rejected_override_segments: list[dict[str, Any]] = []
    accepted_override_segments: list[dict[str, Any]] = []
    index = 0
    while index < len(frames):
        if not proposed_changed[index]:
            index += 1
            continue
        end = index
        while end + 1 < len(frames) and proposed_changed[end + 1] and frames[end + 1] == frames[end] + 1:
            end += 1
        segment_frames = frames[index : end + 1]
        segment_choices = best.path[index : end + 1]
        local_confirmations = _override_frame_confirmations(segment_choices, config)

        for local_index, frame in enumerate(segment_frames):
            chosen = segment_choices[local_index]
            confirmation = local_confirmations[local_index]
            if confirmation is None:
                confirmation = _independent_physics_confirmation(
                    chosen,
                    selected_x1.get(frame) or {},
                    states.get(frame, ShotState.PRE_RELEASE_UNKNOWN),
                    physics_prior,
                    config,
                    timestamps.get(frame),
                )
            if confirmation is None:
                override_status[frame] = "REJECTED_UNCONFIRMED"
                continue
            guard_reason = _free_flight_override_guard(
                chosen,
                selected_x1.get(frame) or {},
                states.get(frame, ShotState.PRE_RELEASE_UNKNOWN),
                wrists.get(frame),
                physics_prior,
                config,
                timestamps.get(frame),
            )
            override_status[frame] = guard_reason or confirmation


        _bridge_release_epoch_prefix(
            segment_frames,
            segment_choices,
            override_status,
            states,
            wrists,
            selected_x1,
            timestamps,
            x2_payload,
            config,
        )

        interpolated_bridge_points.update(_bridge_short_rejected_flight_gaps(
            segment_frames,
            segment_choices,
            override_status,
            states,
            physics_prior,
            selected_x1,
            timestamps,
            config,
        ))

        # Summarize contiguous accepted/rejected sub-runs rather than reporting
        # the original coarse divergence segment as one all-or-nothing decision.
        sub_start = 0
        while sub_start < len(segment_frames):
            status = override_status[segment_frames[sub_start]]
            accepted = status in _ACCEPTED_OVERRIDE_STATUSES
            sub_end = sub_start
            while sub_end + 1 < len(segment_frames):
                nxt_status = override_status[segment_frames[sub_end + 1]]
                nxt_accepted = nxt_status in _ACCEPTED_OVERRIDE_STATUSES
                if nxt_accepted != accepted or (accepted and nxt_status != status):
                    break
                sub_end += 1
            run_frames = segment_frames[sub_start : sub_end + 1]
            if accepted:
                accepted_override_segments.append({"frames": run_frames, "confirmation": status})
            else:
                rejected_override_segments.append({"frames": run_frames, "reason": status})
            sub_start = sub_end + 1
        index = end + 1

    timeline: list[dict[str, Any]] = []
    ambiguous_count = 0
    physics_judged = 0
    changed = 0
    proposed_changed_count = int(sum(proposed_changed))
    rejected_override_frames = 0

    for position, (frame, chosen) in enumerate(zip(frames, best.path)):
        state = states.get(frame, ShotState.PRE_RELEASE_UNKNOWN)
        x1_item = selected_x1.get(frame) or {}
        status = override_status.get(frame)
        if proposed_changed[position] and isinstance(status, str) and status.startswith("REJECTED_") and x1_item:
            rejected_override_frames += 1
            item = _x1_fallback_item(frame, state, x1_item, timestamps.get(frame), reason=status)
            if item["decision_status"] == "AMBIGUOUS":
                ambiguous_count += 1
            timeline.append(item)
            continue

        alternatives = per_frame_alternatives[frame]
        chosen_id = chosen.observation_id if chosen is not None else None
        chosen_final_score = alternatives.get(chosen_id, best.score)
        runner = max((score for key, score in alternatives.items() if key != chosen_id), default=None)
        margin = chosen_final_score - runner if runner is not None else None
        decision_status = "AMBIGUOUS" if margin is not None and margin <= config.ambiguity_margin else "SELECTED"
        if decision_status == "AMBIGUOUS":
            ambiguous_count += 1

        x1_id = x1_item.get("observation_id")
        bridge_point = interpolated_bridge_points.get(frame)
        if chosen is None and status == "TEMPORAL_INTERPOLATED_FLIGHT_BRIDGE" and bridge_point is not None:
            if x1_id is not None or str(x1_item.get("observation_type") or "MISSING") != "MISSING":
                changed += 1
            timeline.append({
                "frame_index": frame,
                "timestamp": timestamps.get(frame),
                "state": state.value,
                "observation_type": "INTERPOLATED_X3_FLIGHT",
                "decision_status": "SELECTED",
                "observation_id": None,
                "center_x_px": round(float(bridge_point["center_x_px"]), 4),
                "center_y_px": round(float(bridge_point["center_y_px"]), 4),
                "apparent_short_side_px": (
                    round(float(bridge_point["apparent_short_side_px"]), 4)
                    if bridge_point.get("apparent_short_side_px") is not None
                    else None
                ),
                "sources": [],
                "is_x1_selected": False,
                "is_x1_anchor": False,
                "whole_path_margin": round(margin, 6) if margin is not None else None,
                "selection_origin": "X3_TEMPORAL_INTERPOLATION",
                "override_confirmation": status,
                "evidence_components": {
                    "interpolation_alpha": round(float(bridge_point["alpha"]), 6),
                    "left_frame": int(bridge_point["left_frame"]),
                    "right_frame": int(bridge_point["right_frame"]),
                },
            })
            continue

        if chosen is None:
            # If X1 itself had a non-missing provenance at this frame and the
            # proposal was accepted only because neighboring alternatives were
            # confirmed, keep the X3 missing state explicit.
            if x1_id is not None or str(x1_item.get("observation_type") or "MISSING") != "MISSING":
                changed += 1
            timeline.append({
                "frame_index": frame,
                "timestamp": timestamps.get(frame),
                "state": state.value,
                "observation_type": "MISSING",
                "decision_status": decision_status,
                "observation_id": None,
                "center_x_px": None,
                "center_y_px": None,
                "apparent_short_side_px": None,
                "sources": [],
                "is_x1_selected": False,
                "is_x1_anchor": False,
                "whole_path_margin": margin,
                "selection_origin": "X3_CONFIRMED_OVERRIDE" if status else "X3_PATH",
                "override_confirmation": status,
                "evidence_components": None,
            })
            continue

        if chosen.observation_id != x1_id:
            changed += 1
        components = best_component_cache.get((frame, chosen.observation_id), {})
        if state in {ShotState.FREE_FLIGHT, ShotState.NEAR_RIM} and physics_prior is not None:
            physics_judged += 1
        if len(chosen.sources) > 1:
            observation_type = "OBSERVED_MULTI_EYE"
        elif chosen.raw_confidence < 0.25:
            observation_type = "OBSERVED_LOW_CONF_RESCUED"
        else:
            observation_type = "OBSERVED_SINGLE_EYE"
        rounded_components = {
            key: (round(float(value), 6) if value is not None else None)
            for key, value in components.items()
        }
        timeline.append({
            "frame_index": frame,
            "timestamp": chosen.timestamp,
            "state": state.value,
            "observation_type": observation_type,
            "decision_status": decision_status,
            "observation_id": chosen.observation_id,
            "center_x_px": round(chosen.center_x, 4),
            "center_y_px": round(chosen.center_y, 4),
            "apparent_short_side_px": round(chosen.short_side, 4) if chosen.short_side is not None else None,
            "raw_confidence": round(chosen.raw_confidence, 6),
            "detector_score": round(chosen.detector_score, 6),
            "sources": list(chosen.sources),
            "is_x1_selected": chosen.is_x1_selected,
            "is_x1_anchor": chosen.is_x1_anchor,
            "whole_path_margin": round(margin, 6) if margin is not None else None,
            "selection_origin": "X3_CONFIRMED_OVERRIDE" if status else "X3_AGREES_X1",
            "override_confirmation": status,
            "evidence_components": rounded_components,
        })

    # Reacquisition is a property of the final emitted path after X1 safety
    # fallbacks, not of an intermediate beam hypothesis.
    final_reacquisition_frames: list[int] = []
    final_missing_run = 0
    for item in timeline:
        if item.get("observation_type") == "MISSING":
            final_missing_run += 1
            continue
        components = item.get("evidence_components")
        if isinstance(components, dict):
            components["reacquisition"] = 1.0 if final_missing_run > 0 else 0.0
        if final_missing_run > 0 and item.get("observation_type") in {
            "OBSERVED_MULTI_EYE",
            "OBSERVED_LOW_CONF_RESCUED",
            "OBSERVED_SINGLE_EYE",
        }:
            final_reacquisition_frames.append(int(item["frame_index"]))
        final_missing_run = 0

    state_counts = {state.value: sum(item["state"] == state.value for item in timeline) for state in ShotState}
    near_rim_available = bool(rims)
    missing_count = sum(item["observation_type"] == "MISSING" for item in timeline)
    return {
        "contract_version": CONTRACT_VERSION,
        "benchmark_id": x1_payload.get("benchmark_id"),
        "source_video_sha256": x1_payload.get("source_video_sha256"),
        "method": {
            "name": "State-Aware Offline Basketball Identity Fusion V0.6",
            "causal": False,
            "uses_future_frames": True,
            "components": [
                "Human-Ball-conditioned evidence weighting with explicit validity",
                "PRE_RELEASE_UNKNOWN state outside Human-Ball evidence support",
                "multi-hypothesis beam search",
                "delayed whole-path decision",
                "X1-rooted identity refinement",
                "hard no-teleport kinematic edge gating",
                "frame-local direct/independent-physics override plus release-epoch continuity and short temporal candidate/interpolation bridge",
                "short-gap missing-state survival and reacquisition",
                "release-rooted independent candidate bootstrap for free-flight physics",
                "post-release independent-physics confirmation, provenance-marked short interpolation, and guards",
                "explicit ambiguity/interpolation/missing provenance",
                "near-rim state interface gated by explicit rim evidence",
            ],
            "physics_policy": "independent_release_bootstrap_judges_candidates_and_short_interpolation_but_never_counts_interpolation_as_direct_evidence",
            "identity_policy": "hard_reachability_then_confirmed_override; short release-epoch prefixes may use wrist/contact continuity; short beam-missing flight holes may be provenance-marked interpolation; else preserve_x1",
            "near_rim_policy": (
                "active_from_explicit_rim_evidence" if near_rim_available else "reserved_not_activated_without_rim_evidence"
            ),
            "canonical_tuning_policy": "X3_V0_EXPOSED_TEST01_TEST02_X3_1_EXPOSED_TEST03_TEST04_ALL_REGRESSION_ONLY_NO_PARAMETER_TUNING",
            "config": asdict(config),
        },
        "state_context": {
            "strict_release_frame": strict_release,
            "near_rim_evidence_available": near_rim_available,
            "state_counts": state_counts,
        },
        "physics_prior": (
            {
                "status": "AVAILABLE",
                "support_frames": physics_prior["support_frames"],
                "support_count": physics_prior["support_count"],
                "policy": "image-space quadratic consistency only; no metric gravity claim",
                "support_source": physics_prior.get("support_source"),
                "bootstrap_anchor_frame": physics_prior.get("bootstrap_anchor_frame"),
                "bootstrap_seed_end_frame": physics_prior.get("bootstrap_seed_end_frame"),
            }
            if physics_prior is not None
            else {"status": "UNAVAILABLE", "support_frames": [], "support_count": 0}
        ),
        "override_diagnostics": {
            "accepted_segments": accepted_override_segments,
            "rejected_segments": rejected_override_segments,
            "hard_gate_rejected_unique_edge_count": len(rejected_edges),
        },
        "summary": {
            "frame_count": len(timeline),
            "selected_observation_count": len(timeline) - missing_count,
            "missing_frame_count": missing_count,
            "ambiguous_decision_frame_count": ambiguous_count,
            "proposed_change_from_x1_frame_count": proposed_changed_count,
            "changed_from_x1_frame_count": changed,
            "rejected_override_frame_count": rejected_override_frames,
            "x1_agreement_rate": round((len(timeline) - changed) / max(len(timeline), 1), 6),
            "reacquisition_count": len(final_reacquisition_frames),
            "reacquisition_frames": final_reacquisition_frames,
            "proposed_reacquisition_frames": list(replay.reacquisition_frames or []),
            "physics_judged_frame_count": physics_judged,
            "hard_gate_rejected_unique_edge_count": len(rejected_edges),
            "accepted_override_segment_count": len(accepted_override_segments),
            "rejected_override_segment_count": len(rejected_override_segments),
            "final_beam_hypothesis_count": len(beam),
            "best_path_score": round(best.score, 6),
            "runner_up_path_score": round(beam[1].score, 6) if len(beam) > 1 else None,
            "final_path_margin": round(best.score - beam[1].score, 6) if len(beam) > 1 else None,
        },
        "track": timeline,
    }


def trusted_flight_from_x3(
    x3_payload: dict[str, Any],
    strict_release_frame: int | None,
    *,
    minimum_points: int = 10,
    minimum_span_seconds: float = 0.30,
    maximum_span_seconds: float = 0.50,
) -> dict[str, Any]:
    """Re-qualify temporal support after X3 without changing metric geometry."""
    if strict_release_frame is None:
        return {"status": "INSUFFICIENT_DATA", "point_count": 0, "reason": "strict release unavailable"}
    eligible = [
        item
        for item in x3_payload.get("track") or []
        if int(item["frame_index"]) > int(strict_release_frame)
        and item.get("observation_type") in {"OBSERVED_MULTI_EYE", "OBSERVED_LOW_CONF_RESCUED"}
        and item.get("decision_status") == "SELECTED"
        and item.get("timestamp") is not None
    ]
    if not eligible:
        return {"status": "INSUFFICIENT_DATA", "point_count": 0, "reason": "no eligible direct X3 observations"}
    eligible.sort(key=lambda item: float(item["timestamp"]))

    segments: list[list[dict[str, Any]]] = [[]]
    gaps = [float(eligible[i + 1]["timestamp"]) - float(eligible[i]["timestamp"]) for i in range(len(eligible) - 1)]
    positive = [gap for gap in gaps if gap > 0]
    allowed_gap = max(0.001, float(np.median(positive)) * 2.5) if positive else None
    for item in eligible:
        if segments[-1] and allowed_gap is not None and float(item["timestamp"]) - float(segments[-1][-1]["timestamp"]) > allowed_gap:
            segments.append([])
        segments[-1].append(item)

    for segment in segments:
        if not segment:
            continue
        start_time = float(segment[0]["timestamp"])
        window = [item for item in segment if float(item["timestamp"]) - start_time <= maximum_span_seconds + 1e-9]
        if len(window) < minimum_points:
            continue
        span = float(window[-1]["timestamp"]) - float(window[0]["timestamp"])
        if span < minimum_span_seconds:
            continue
        return {
            "status": "AVAILABLE",
            "start_frame": int(window[0]["frame_index"]),
            "end_frame": int(window[-1]["frame_index"]),
            "point_count": len(window),
            "temporal_span_ms": span * 1000.0,
            "frames": [int(item["frame_index"]) for item in window],
            "allowed_gap_s": allowed_gap,
            "quality_flags": [
                "state_aware_identity_supported",
                "direct_multi_eye_or_low_conf_rescued_only",
                "ambiguous_decisions_excluded",
                "metric_geometry_still_withheld",
            ],
        }
    return {
        "status": "INSUFFICIENT_DATA",
        "point_count": 0,
        "reason": "no X3 direct segment satisfies 0.30 s / 10-observation support gate",
        "eligible_observation_count": len(eligible),
        "allowed_gap_s": allowed_gap,
    }
