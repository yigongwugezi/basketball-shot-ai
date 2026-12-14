from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import exp, hypot, log
from typing import Any

import numpy as np

from backend.p_eye_state_aware_fusion import (
    Candidate,
    StateAwareFusionConfig,
    _hard_reachable,
    build_candidates,
)


CONTRACT_VERSION = "P-EYE-X4-TRAJECTORY-KINEMATIC-IDENTITY-V0.7"


@dataclass(frozen=True, slots=True)
class TrajectoryKinematicConfig:
    """Trajectory-level refinement after X3.7.

    X4 is intentionally a new layer instead of another frame-local X3 patch.
    It treats post-release ball identity as one continuous trajectory.  The
    numeric defaults are structural, dimensionless motion tolerances and are
    not tuned on CANONICAL_EYE_TEST_01..04.
    """

    beam_width: int = 32
    max_candidates_per_frame: int = 12
    max_missing_gap_frames: int = 2
    max_kinematic_outlier_gap_frames: int = 2

    seed_min_direct_points: int = 5
    seed_max_direct_points: int = 7
    seed_max_seconds: float = 0.35
    optimize_max_seconds: float = 1.45

    # Candidate evidence is useful, but trajectory consistency deliberately
    # dominates this layer.
    detector_weight: float = 0.18
    raw_confidence_weight: float = 0.08
    bidirectional_weight: float = 0.10
    source_consensus_weight: float = 0.10
    x3_keep_bonus: float = 0.08
    direct_observation_bonus: float = 0.08

    corridor_weight: float = 0.32
    second_order_weight: float = 0.72
    speed_preservation_weight: float = 0.24
    direction_weight: float = 0.18
    size_weight: float = 0.08
    static_lock_penalty_weight: float = 0.42
    missing_penalty: float = 0.85

    corridor_scale_short_sides: float = 3.5
    corridor_decay_after_seconds: float = 0.55
    corridor_decay_seconds: float = 0.65
    second_order_scale_short_sides: float = 2.4
    hard_second_order_gate_short_sides: float = 6.0
    speed_log_scale: float = 0.75
    direction_soft_floor_speed_short_sides: float = 0.35
    size_log_scale: float = 0.45

    static_cluster_radius_short_sides: float = 0.90
    static_cluster_min_frames: int = 5
    static_lock_expected_motion_short_sides: float = 0.75

    # Publishing a different identity needs a trajectory-level gain, not just
    # one attractive frame.  The gain is measured in normalized kinematic
    # violation cost over a segment with context on both sides.
    publish_min_direct_support: int = 1
    publish_min_direct_fraction: float = 0.34
    publish_min_kinematic_gain: float = 0.65
    publish_context_frames: int = 2

    # Short direct observations can still be false identities.  If a 1-2
    # frame run is enclosed by direct FREE_FLIGHT support and violates the
    # local motion chord strongly enough, quarantine it as non-direct rather
    # than rewarding detector confidence for an impossible stall/jump.
    outlier_bridge_min_expected_step_short_sides: float = 0.40
    outlier_bridge_min_step_ratio: float = 0.35
    outlier_bridge_max_step_ratio: float = 1.85
    outlier_bridge_min_residual_short_sides: float = 0.45


@dataclass(frozen=True, slots=True)
class TrajectoryNode:
    frame_index: int
    timestamp: float
    observation_id: str | None
    center_x: float
    center_y: float
    short_side: float
    raw_confidence: float
    detector_score: float
    sources: tuple[str, ...]
    forward_support: float
    backward_support: float
    is_x3_selected: bool
    direct: bool
    observation_type: str
    origin: str


@dataclass(slots=True)
class _BeamState:
    score: float
    path: list[TrajectoryNode | None]
    missing_run: int
    last_observation: TrajectoryNode | None
    previous_observation: TrajectoryNode | None


def _clip01(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _x3_by_frame(x3_payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(item["frame_index"]): item for item in x3_payload.get("track") or []}


def _node_from_candidate(candidate: Candidate, *, is_x3_selected: bool = False) -> TrajectoryNode:
    return TrajectoryNode(
        frame_index=int(candidate.frame_index),
        timestamp=float(candidate.timestamp if candidate.timestamp is not None else candidate.frame_index / 30.0),
        observation_id=str(candidate.observation_id),
        center_x=float(candidate.center_x),
        center_y=float(candidate.center_y),
        short_side=max(float(candidate.short_side or 20.0), 1.0),
        raw_confidence=_clip01(candidate.raw_confidence),
        detector_score=_clip01(candidate.detector_score),
        sources=tuple(candidate.sources),
        forward_support=_clip01(candidate.forward_support),
        backward_support=_clip01(candidate.backward_support),
        is_x3_selected=bool(is_x3_selected),
        direct=True,
        observation_type="OBSERVED_CANDIDATE",
        origin="X1_CANDIDATE_POOL",
    )


def _node_from_x3_item(item: dict[str, Any]) -> TrajectoryNode | None:
    if item.get("center_x_px") is None or item.get("center_y_px") is None:
        return None
    observation_type = str(item.get("observation_type") or "MISSING")
    direct = observation_type in {
        "OBSERVED_MULTI_EYE",
        "OBSERVED_LOW_CONF_RESCUED",
        "OBSERVED_SINGLE_EYE",
    }
    timestamp = item.get("timestamp")
    frame = int(item["frame_index"])
    return TrajectoryNode(
        frame_index=frame,
        timestamp=float(timestamp if timestamp is not None else frame / 30.0),
        observation_id=(str(item["observation_id"]) if item.get("observation_id") is not None else None),
        center_x=float(item["center_x_px"]),
        center_y=float(item["center_y_px"]),
        short_side=max(float(item.get("apparent_short_side_px") or 20.0), 1.0),
        raw_confidence=_clip01(item.get("raw_confidence")),
        detector_score=_clip01(item.get("detector_score")),
        sources=tuple(item.get("sources") or []),
        forward_support=0.0,
        backward_support=0.0,
        is_x3_selected=True,
        direct=direct,
        observation_type=observation_type,
        origin="X3_SELECTED",
    )


def _same_position(a: TrajectoryNode | None, b: TrajectoryNode | None) -> bool:
    if a is None or b is None:
        return a is b
    if a.observation_id is not None and b.observation_id is not None and a.observation_id == b.observation_id:
        return True
    scale = max((a.short_side + b.short_side) / 2.0, 1.0)
    return hypot(a.center_x - b.center_x, a.center_y - b.center_y) <= 0.12 * scale


def _candidate_evidence(node: TrajectoryNode) -> float:
    bidirectional = (node.forward_support + node.backward_support) / 2.0
    source_consensus = 1.0 - exp(-max(0, len(node.sources) - 1))
    return (
        0.39 * node.detector_score
        + 0.20 * node.raw_confidence
        + 0.21 * bidirectional
        + 0.20 * source_consensus
    )


def _size_score(previous: TrajectoryNode | None, current: TrajectoryNode, config: TrajectoryKinematicConfig) -> float:
    if previous is None:
        return 0.5
    ratio = max(current.short_side, 1e-6) / max(previous.short_side, 1e-6)
    return float(exp(-abs(log(ratio)) / max(config.size_log_scale, 1e-6)))


def _seed_eligible(item: dict[str, Any]) -> bool:
    if item.get("center_x_px") is None or item.get("center_y_px") is None or item.get("timestamp") is None:
        return False
    if str(item.get("state") or "") not in {"FREE_FLIGHT", "NEAR_RIM"}:
        return False
    observation_type = str(item.get("observation_type") or "")
    if observation_type not in {"OBSERVED_MULTI_EYE", "OBSERVED_LOW_CONF_RESCUED", "OBSERVED_SINGLE_EYE"}:
        return False
    confirmation = item.get("override_confirmation")
    sources = list(item.get("sources") or [])
    return (
        len(sources) >= 2
        or confirmation in {
            "STRONG_DIRECT",
            "MULTIFRAME_DIRECT",
            "INDEPENDENT_PHYSICS_DIRECT",
            "RELEASE_EPOCH_CONTINUITY_BRIDGE",
        }
    )


def _fit_release_seed_prior(
    x3_track: list[dict[str, Any]],
    strict_release_frame: int,
    config: TrajectoryKinematicConfig,
) -> dict[str, Any] | None:
    post = [
        item
        for item in x3_track
        if int(item["frame_index"]) > int(strict_release_frame) and _seed_eligible(item)
    ]
    if not post:
        return None
    post.sort(key=lambda item: float(item["timestamp"]))
    start_time = float(post[0]["timestamp"])
    eligible = [
        item
        for item in post
        if float(item["timestamp"]) - start_time <= config.seed_max_seconds
    ][: config.seed_max_direct_points]
    if len(eligible) < config.seed_min_direct_points:
        return None

    # V0.1 causal seed rule: only the minimum earliest direct support is
    # immutable.  Later direct observations are deliberately left outside the
    # seed so X4 can judge them with trajectory-level kinematics.  V0 used all
    # available early direct points (up to seed_max_direct_points), which could
    # make an early stall/identity error part of the prior and therefore
    # impossible for the optimizer to correct.
    seed = eligible[: config.seed_min_direct_points]

    times = np.asarray([float(item["timestamp"]) - start_time for item in seed], dtype=float)
    xs = np.asarray([float(item["center_x_px"]) for item in seed], dtype=float)
    ys = np.asarray([float(item["center_y_px"]) for item in seed], dtype=float)
    sizes = np.asarray([float(item.get("apparent_short_side_px") or 20.0) for item in seed], dtype=float)

    mask = np.ones(len(seed), dtype=bool)
    coeff_x = coeff_y = None
    for _ in range(2):
        if int(np.sum(mask)) < config.seed_min_direct_points:
            return None
        degree = 2 if int(np.sum(mask)) >= 5 else 1
        coeff_x = np.polyfit(times[mask], xs[mask], degree)
        coeff_y = np.polyfit(times[mask], ys[mask], degree)
        pred_x = np.polyval(coeff_x, times)
        pred_y = np.polyval(coeff_y, times)
        residual = np.hypot(xs - pred_x, ys - pred_y) / np.maximum(sizes, 1.0)
        median = float(np.median(residual[mask]))
        mad = float(np.median(np.abs(residual[mask] - median)))
        threshold = max(1.25, median + 3.0 * max(mad, 0.12))
        mask = residual <= threshold

    if coeff_x is None or coeff_y is None or int(np.sum(mask)) < config.seed_min_direct_points:
        return None
    support = [seed[index] for index in range(len(seed)) if bool(mask[index])]
    return {
        "status": "AVAILABLE",
        "start_time": start_time,
        "coeff_x": coeff_x,
        "coeff_y": coeff_y,
        "median_short_side": float(np.median(sizes[mask])),
        "support_frames": [int(item["frame_index"]) for item in support],
        "support_count": len(support),
        "eligible_frames": [int(item["frame_index"]) for item in eligible],
        "quarantined_tail_frames": [
            int(item["frame_index"]) for item in eligible[config.seed_min_direct_points :]
        ],
        "seed_end_frame": max(int(item["frame_index"]) for item in support),
        "seed_end_time": max(float(item["timestamp"]) for item in support),
        "support_source": "X3_RELEASE_ROOTED_CAUSAL_DIRECT_SEED",
    }


def _corridor_score(node: TrajectoryNode, prior: dict[str, Any], config: TrajectoryKinematicConfig) -> tuple[float, float]:
    t = float(node.timestamp) - float(prior["start_time"])
    pred_x = float(np.polyval(prior["coeff_x"], t))
    pred_y = float(np.polyval(prior["coeff_y"], t))
    scale = max(node.short_side, float(prior["median_short_side"]), 1.0)
    residual_short_sides = hypot(node.center_x - pred_x, node.center_y - pred_y) / scale
    normalized = residual_short_sides / max(config.corridor_scale_short_sides, 1e-6)
    raw = float(exp(-0.5 * normalized**2))
    elapsed_after_decay = max(0.0, t - config.corridor_decay_after_seconds)
    decay = exp(-elapsed_after_decay / max(config.corridor_decay_seconds, 1e-6))
    return float(0.5 + (raw - 0.5) * decay), float(residual_short_sides)


def _velocity(a: TrajectoryNode, b: TrajectoryNode) -> tuple[float, float, float]:
    dt = max(float(b.timestamp) - float(a.timestamp), 1e-6)
    return (b.center_x - a.center_x) / dt, (b.center_y - a.center_y) / dt, dt


def _second_order_metrics(
    older: TrajectoryNode | None,
    previous: TrajectoryNode | None,
    current: TrajectoryNode,
    config: TrajectoryKinematicConfig,
) -> dict[str, float]:
    if older is None or previous is None:
        return {
            "second_order_score": 0.55,
            "second_order_residual_short_sides": 0.0,
            "speed_score": 0.55,
            "direction_score": 0.55,
            "incoming_speed_short_sides_per_frame": 0.0,
            "outgoing_speed_short_sides_per_frame": 0.0,
        }

    vx1, vy1, dt1 = _velocity(older, previous)
    dt2 = max(float(current.timestamp) - float(previous.timestamp), 1e-6)
    predicted_x = previous.center_x + vx1 * dt2
    predicted_y = previous.center_y + vy1 * dt2
    scale = max((older.short_side + previous.short_side + current.short_side) / 3.0, 1.0)
    residual = hypot(current.center_x - predicted_x, current.center_y - predicted_y)
    # Missing/reacquired gaps get more tolerance approximately with gap^1.5.
    nominal_dt = max(dt1, 1e-6)
    gap_factor = max(dt2 / nominal_dt, 1.0) ** 1.5
    residual_short_sides = residual / (scale * gap_factor)
    normalized = residual_short_sides / max(config.second_order_scale_short_sides, 1e-6)
    second_order_score = float(exp(-0.5 * normalized**2))

    vx2 = (current.center_x - previous.center_x) / dt2
    vy2 = (current.center_y - previous.center_y) / dt2
    speed1 = hypot(vx1, vy1)
    speed2 = hypot(vx2, vy2)
    eps = scale / max((dt1 + dt2) / 2.0, 1e-6) * 0.05
    speed_score = float(exp(-abs(log((speed2 + eps) / (speed1 + eps))) / max(config.speed_log_scale, 1e-6)))

    denominator = max(speed1 * speed2, 1e-9)
    cosine = (vx1 * vx2 + vy1 * vy2) / denominator if denominator > 1e-9 else 1.0
    cosine = max(-1.0, min(1.0, cosine))
    direction_score = float((cosine + 1.0) / 2.0)

    # Convert speed to apparent short sides per nominal frame so this remains
    # comparable across video resolutions and frame rates.
    speed1_sspf = speed1 * nominal_dt / scale
    speed2_sspf = speed2 * dt2 / scale
    return {
        "second_order_score": second_order_score,
        "second_order_residual_short_sides": float(residual_short_sides),
        "speed_score": speed_score,
        "direction_score": direction_score,
        "incoming_speed_short_sides_per_frame": float(speed1_sspf),
        "outgoing_speed_short_sides_per_frame": float(speed2_sspf),
    }


def _candidate_pools(
    x1_payload: dict[str, Any],
    x3_payload: dict[str, Any],
    config: TrajectoryKinematicConfig,
) -> dict[int, list[TrajectoryNode]]:
    x3 = _x3_by_frame(x3_payload)
    base = build_candidates(
        x1_payload,
        StateAwareFusionConfig(max_candidates_per_frame=max(config.max_candidates_per_frame, 12)),
    )
    pools: dict[int, list[TrajectoryNode]] = {}
    for frame, candidates in base.items():
        x3_item = x3.get(frame)
        x3_id = x3_item.get("observation_id") if x3_item else None
        nodes = [_node_from_candidate(candidate, is_x3_selected=(candidate.observation_id == x3_id)) for candidate in candidates]
        x3_node = _node_from_x3_item(x3_item) if x3_item else None
        if x3_node is not None and not any(_same_position(node, x3_node) for node in nodes):
            nodes.append(x3_node)
        elif x3_node is not None:
            nodes = [
                replace(
                    node,
                    is_x3_selected=True,
                    origin="X1_CANDIDATE_POOL+X3_SELECTED",
                    observation_type=x3_node.observation_type,
                )
                if _same_position(node, x3_node)
                else node
                for node in nodes
            ]
        nodes.sort(
            key=lambda node: _candidate_evidence(node) + (0.12 if node.is_x3_selected else 0.0),
            reverse=True,
        )
        pools[frame] = nodes[: config.max_candidates_per_frame]
        if x3_node is not None and not any(_same_position(node, x3_node) for node in pools[frame]):
            pools[frame].append(x3_node)
    return pools


def _stationary_support(
    pools: dict[int, list[TrajectoryNode]],
    frames: list[int],
    config: TrajectoryKinematicConfig,
) -> dict[tuple[int, str | None, int, int], int]:
    """Count frames containing a candidate at essentially the same image locus.

    Repeated detections of a rim/backboard highlight are static in image space;
    the moving ball typically visits one such locus only briefly.  The count is
    only a risk signal and is waived when second-order motion predicts a smooth
    arrival at that locus.
    """
    frame_nodes = {frame: pools.get(frame, []) for frame in frames}
    output: dict[tuple[int, str | None, int, int], int] = {}
    for frame in frames:
        for node in frame_nodes[frame]:
            scale = max(node.short_side, 1.0)
            radius = config.static_cluster_radius_short_sides * scale
            count = 0
            for other_frame in frames:
                if any(
                    hypot(other.center_x - node.center_x, other.center_y - node.center_y)
                    <= radius * max(other.short_side / scale, 0.65)
                    for other in frame_nodes[other_frame]
                ):
                    count += 1
            key = (frame, node.observation_id, int(round(node.center_x * 10)), int(round(node.center_y * 10)))
            output[key] = count
    return output


def _static_support_for(node: TrajectoryNode, support: dict[tuple[int, str | None, int, int], int]) -> int:
    key = (node.frame_index, node.observation_id, int(round(node.center_x * 10)), int(round(node.center_y * 10)))
    return int(support.get(key, 0))


def _hard_reachable_nodes(previous: TrajectoryNode | None, current: TrajectoryNode) -> bool:
    if previous is None:
        return True
    prev = Candidate(
        previous.frame_index,
        previous.timestamp,
        str(previous.observation_id or f"x4:{previous.frame_index}"),
        previous.center_x,
        previous.center_y,
        previous.short_side,
        previous.raw_confidence,
        previous.detector_score,
        previous.sources,
        previous.forward_support,
        previous.backward_support,
    )
    cur = Candidate(
        current.frame_index,
        current.timestamp,
        str(current.observation_id or f"x4:{current.frame_index}"),
        current.center_x,
        current.center_y,
        current.short_side,
        current.raw_confidence,
        current.detector_score,
        current.sources,
        current.forward_support,
        current.backward_support,
    )
    return _hard_reachable(prev, cur, StateAwareFusionConfig())


def _node_increment(
    state: _BeamState,
    node: TrajectoryNode,
    prior: dict[str, Any],
    static_support: dict[tuple[int, str | None, int, int], int],
    config: TrajectoryKinematicConfig,
    *,
    near_rim: bool,
) -> tuple[float, dict[str, float]] | None:
    if not _hard_reachable_nodes(state.last_observation, node):
        return None

    evidence = _candidate_evidence(node)
    corridor, corridor_residual = _corridor_score(node, prior, config)
    metrics = _second_order_metrics(state.previous_observation, state.last_observation, node, config)

    # In ordinary FREE_FLIGHT a many-diameter constant-velocity prediction
    # error is a hard identity violation.  Explicit NEAR_RIM evidence relaxes
    # this because physical interaction may cause a real motion discontinuity.
    if (
        not near_rim
        and state.previous_observation is not None
        and state.last_observation is not None
        and metrics["second_order_residual_short_sides"] > config.hard_second_order_gate_short_sides
        and corridor < 0.20
    ):
        return None

    static_count = _static_support_for(node, static_support)
    static_risk = 0.0
    if (
        static_count >= config.static_cluster_min_frames
        and metrics["incoming_speed_short_sides_per_frame"] >= config.static_lock_expected_motion_short_sides
    ):
        # If local second-order motion predicts arrival at this exact locus,
        # waive most of the static-object penalty so a real ball can reach the
        # rim.  A premature snap-to-rim has poor second-order consistency and
        # receives the full penalty.
        static_risk = (static_count - config.static_cluster_min_frames + 1) / max(config.static_cluster_min_frames, 1)
        static_risk *= max(0.0, 1.0 - metrics["second_order_score"])

    direction_score = metrics["direction_score"]
    if metrics["incoming_speed_short_sides_per_frame"] < config.direction_soft_floor_speed_short_sides:
        direction_score = 0.55

    score = (
        config.detector_weight * node.detector_score
        + config.raw_confidence_weight * node.raw_confidence
        + config.bidirectional_weight * ((node.forward_support + node.backward_support) / 2.0)
        + config.source_consensus_weight * (1.0 - exp(-max(0, len(node.sources) - 1)))
        + config.corridor_weight * corridor
        + config.second_order_weight * metrics["second_order_score"]
        + config.speed_preservation_weight * metrics["speed_score"]
        + config.direction_weight * direction_score
        + config.size_weight * _size_score(state.last_observation, node, config)
        + (config.x3_keep_bonus if node.is_x3_selected else 0.0)
        + (config.direct_observation_bonus if node.direct else 0.0)
        - config.static_lock_penalty_weight * static_risk
    )
    return float(score), {
        "candidate_evidence": float(evidence),
        "corridor": float(corridor),
        "corridor_residual_short_sides": float(corridor_residual),
        **metrics,
        "static_support_frames": float(static_count),
        "static_lock_risk": float(static_risk),
    }


def _copy_beam(state: _BeamState) -> _BeamState:
    return _BeamState(
        score=state.score,
        path=list(state.path),
        missing_run=state.missing_run,
        last_observation=state.last_observation,
        previous_observation=state.previous_observation,
    )


def _x3_node_sequence(x3_by_frame: dict[int, dict[str, Any]], frames: list[int]) -> list[TrajectoryNode | None]:
    return [_node_from_x3_item(x3_by_frame.get(frame) or {}) for frame in frames]


def _triple_violation(a: TrajectoryNode | None, b: TrajectoryNode | None, c: TrajectoryNode | None, config: TrajectoryKinematicConfig) -> float:
    if a is None or b is None or c is None:
        return 0.55
    metrics = _second_order_metrics(a, b, c, config)
    residual = metrics["second_order_residual_short_sides"] / max(config.second_order_scale_short_sides, 1e-6)
    speed_cost = 1.0 - metrics["speed_score"]
    direction_cost = 1.0 - metrics["direction_score"]
    return float(min(residual, 8.0) + 0.70 * speed_cost + 0.45 * direction_cost)


def _trajectory_violation(nodes: list[TrajectoryNode | None], config: TrajectoryKinematicConfig) -> float:
    if len(nodes) < 3:
        return 0.0
    return float(sum(_triple_violation(nodes[i - 2], nodes[i - 1], nodes[i], config) for i in range(2, len(nodes))))


def _divergence_segments(
    frames: list[int],
    proposed: dict[int, TrajectoryNode | None],
    baseline: dict[int, TrajectoryNode | None],
) -> list[list[int]]:
    divergent = [frame for frame in frames if not _same_position(proposed.get(frame), baseline.get(frame))]
    if not divergent:
        return []
    segments: list[list[int]] = [[divergent[0]]]
    for frame in divergent[1:]:
        if frame == segments[-1][-1] + 1:
            segments[-1].append(frame)
        else:
            segments.append([frame])
    return segments


def _interpolate_short_missing(
    proposed: dict[int, TrajectoryNode | None],
    frames: list[int],
    config: TrajectoryKinematicConfig,
) -> dict[int, TrajectoryNode]:
    generated: dict[int, TrajectoryNode] = {}
    index = 0
    while index < len(frames):
        if proposed.get(frames[index]) is not None:
            index += 1
            continue
        start = index
        while index < len(frames) and proposed.get(frames[index]) is None:
            index += 1
        end = index
        gap_frames = frames[start:end]
        if not gap_frames or len(gap_frames) > config.max_missing_gap_frames or start == 0 or end >= len(frames):
            continue
        left = proposed.get(frames[start - 1])
        right = proposed.get(frames[end])
        if left is None or right is None:
            continue
        total_dt = max(right.timestamp - left.timestamp, 1e-6)
        for frame in gap_frames:
            timestamp = left.timestamp + (right.timestamp - left.timestamp) * ((frame - left.frame_index) / max(right.frame_index - left.frame_index, 1))
            alpha = (timestamp - left.timestamp) / total_dt
            node = TrajectoryNode(
                frame_index=frame,
                timestamp=timestamp,
                observation_id=None,
                center_x=(1.0 - alpha) * left.center_x + alpha * right.center_x,
                center_y=(1.0 - alpha) * left.center_y + alpha * right.center_y,
                short_side=(1.0 - alpha) * left.short_side + alpha * right.short_side,
                raw_confidence=0.0,
                detector_score=0.0,
                sources=(),
                forward_support=0.0,
                backward_support=0.0,
                is_x3_selected=False,
                direct=False,
                observation_type="INTERPOLATED_X4_KINEMATIC_GAP",
                origin="X4_KINEMATIC_INTERPOLATION",
            )
            proposed[frame] = node
            generated[frame] = node
    return generated


def _interpolated_outlier_node(
    frame: int,
    left: TrajectoryNode,
    right: TrajectoryNode,
) -> TrajectoryNode:
    denom = max(right.frame_index - left.frame_index, 1)
    alpha = (frame - left.frame_index) / denom
    timestamp = (1.0 - alpha) * left.timestamp + alpha * right.timestamp
    return TrajectoryNode(
        frame_index=frame,
        timestamp=timestamp,
        observation_id=None,
        center_x=(1.0 - alpha) * left.center_x + alpha * right.center_x,
        center_y=(1.0 - alpha) * left.center_y + alpha * right.center_y,
        short_side=(1.0 - alpha) * left.short_side + alpha * right.short_side,
        raw_confidence=0.0,
        detector_score=0.0,
        sources=(),
        forward_support=0.0,
        backward_support=0.0,
        is_x3_selected=False,
        direct=False,
        observation_type="INTERPOLATED_X4_KINEMATIC_OUTLIER",
        origin="X4_KINEMATIC_OUTLIER_QUARANTINE",
    )





def _x4_synthetic(node: TrajectoryNode | None) -> bool:
    return node is not None and node.observation_type in {
        "INTERPOLATED_X4_KINEMATIC_GAP",
        "INTERPOLATED_X4_KINEMATIC_OUTLIER",
        "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE",
    }


def _interpolated_static_island_node(
    frame: int,
    left: TrajectoryNode,
    right: TrajectoryNode,
) -> TrajectoryNode:
    denom = max(right.frame_index - left.frame_index, 1)
    alpha = (frame - left.frame_index) / denom
    timestamp = (1.0 - alpha) * left.timestamp + alpha * right.timestamp
    return TrajectoryNode(
        frame_index=frame,
        timestamp=timestamp,
        observation_id=None,
        center_x=(1.0 - alpha) * left.center_x + alpha * right.center_x,
        center_y=(1.0 - alpha) * left.center_y + alpha * right.center_y,
        short_side=(1.0 - alpha) * left.short_side + alpha * right.short_side,
        raw_confidence=0.0,
        detector_score=0.0,
        sources=(),
        forward_support=0.0,
        backward_support=0.0,
        is_x3_selected=False,
        direct=False,
        observation_type="INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE",
        origin="X4_STATIC_ISLAND_QUARANTINE",
    )


def _quarantine_isolated_static_direct_islands(
    proposed: dict[int, TrajectoryNode | None],
    frames: list[int],
    x3_by_frame: dict[int, dict[str, Any]],
    static_support: dict[tuple[int, str | None, int, int], int],
    interaction_guard_records: list[dict[str, Any]],
    config: TrajectoryKinematicConfig,
) -> tuple[dict[int, TrajectoryNode], list[dict[str, Any]]]:
    """Quarantine one direct static-locus island inside a short synthetic bridge.

    This is deliberately narrower than the ordinary kinematic-outlier pass.
    It only fires after X4 has already synthesized the immediately adjacent
    frames, requires direct evidence to resume within the normal short-gap
    horizon on both sides, and requires the isolated direct point to sit at a
    persistent image-space locus.  The result remains non-direct evidence.

    The real failure class is a rim/backboard candidate that momentarily wins
    between two already-uncertain flight frames.  Treating that single direct
    point as trustworthy creates a visible identity snap; treating the whole
    short island as uncertain is safer for measurement and for identity.
    """
    generated: dict[int, TrajectoryNode] = {}
    records: list[dict[str, Any]] = []
    if len(frames) < 5:
        return generated, records

    protected = {
        int(frame)
        for record in interaction_guard_records
        if record.get("reason") in {
            "ARRIVAL_CONDITIONED_INTERACTION_EVENT_GUARD",
            "ARRIVAL_CONDITIONED_INTERACTION_PRE_ROLL",
        }
        for frame in record.get("frames") or []
    }
    frame_to_pos = {frame: index for index, frame in enumerate(frames)}

    for frame in frames:
        node = proposed.get(frame)
        if node is None or not node.direct or frame in protected:
            continue
        if str((x3_by_frame.get(frame) or {}).get("state") or "") not in {"FREE_FLIGHT", "NEAR_RIM"}:
            continue
        pos = frame_to_pos[frame]
        if pos <= 0 or pos >= len(frames) - 1:
            continue
        left_near = proposed.get(frames[pos - 1])
        right_near = proposed.get(frames[pos + 1])
        if not (_x4_synthetic(left_near) and _x4_synthetic(right_near)):
            continue

        # An isolated point is only suspicious when it occupies a locus that
        # the detector pool repeatedly proposes across many frames.  A genuine
        # moving ball with weak surrounding evidence is not enough by itself.
        static_frames = _static_support_for(node, static_support)
        if static_frames < 2 * config.static_cluster_min_frames:
            continue

        left_anchor: TrajectoryNode | None = None
        right_anchor: TrajectoryNode | None = None
        for delta in range(2, config.max_missing_gap_frames + 1):
            j = pos - delta
            if j >= 0:
                candidate = proposed.get(frames[j])
                if candidate is not None and candidate.direct:
                    left_anchor = candidate
                    break
        for delta in range(2, config.max_missing_gap_frames + 1):
            j = pos + delta
            if j < len(frames):
                candidate = proposed.get(frames[j])
                if candidate is not None and candidate.direct:
                    right_anchor = candidate
                    break
        if left_anchor is None or right_anchor is None:
            continue

        bridge = _interpolated_static_island_node(frame, left_near, right_near)
        scale = max(float(np.median([
            node.short_side,
            left_near.short_side,
            right_near.short_side,
            left_anchor.short_side,
            right_anchor.short_side,
        ])), 1.0)
        residual_ss = hypot(node.center_x - bridge.center_x, node.center_y - bridge.center_y) / scale
        if residual_ss < config.outlier_bridge_min_residual_short_sides:
            continue

        context = [left_anchor, left_near, node, right_near, right_anchor]
        bridged = [left_anchor, left_near, bridge, right_near, right_anchor]
        baseline_cost = _trajectory_violation(context, config)
        bridged_cost = _trajectory_violation(bridged, config)
        gain = baseline_cost - bridged_cost
        if gain < config.publish_min_kinematic_gain:
            continue

        proposed[frame] = bridge
        generated[frame] = bridge
        records.append({
            "frames": [int(frame)],
            "reason": "ISOLATED_STATIC_DIRECT_ISLAND_QUARANTINE",
            "static_support_frames": int(static_frames),
            "bridge_residual_short_sides": round(float(residual_ss), 6),
            "left_direct_anchor_frame": int(left_anchor.frame_index),
            "right_direct_anchor_frame": int(right_anchor.frame_index),
            "baseline_kinematic_cost": round(float(baseline_cost), 6),
            "bridged_kinematic_cost": round(float(bridged_cost), 6),
            "kinematic_gain": round(float(gain), 6),
        })

    return generated, records



def _anchor_chord_residual_short_sides(
    node: TrajectoryNode,
    left_anchor: TrajectoryNode,
    right_anchor: TrajectoryNode,
) -> float:
    total_dt = max(right_anchor.timestamp - left_anchor.timestamp, 1e-6)
    alpha = (node.timestamp - left_anchor.timestamp) / total_dt
    alpha = max(0.0, min(1.0, alpha))
    expected_x = (1.0 - alpha) * left_anchor.center_x + alpha * right_anchor.center_x
    expected_y = (1.0 - alpha) * left_anchor.center_y + alpha * right_anchor.center_y
    scale = max(float(np.median([node.short_side, left_anchor.short_side, right_anchor.short_side])), 1.0)
    return float(hypot(node.center_x - expected_x, node.center_y - expected_y) / scale)


def _reflow_forward_synthetic_run(
    proposed: dict[int, TrajectoryNode | None],
    frames: list[int],
    rescue_pos: int,
    rescue: TrajectoryNode,
    right_anchor: TrajectoryNode,
) -> list[int]:
    """Recompute only future synthetic points after a direct rescue.

    The past synthetic point can encode the incoming branch of a real collision,
    so V0.7 deliberately leaves it untouched.  Future synthetic points are
    derived from the rescued direct observation and the next direct anchor.
    """
    reflowed: list[int] = []
    total_dt = max(right_anchor.timestamp - rescue.timestamp, 1e-6)
    for pos in range(rescue_pos + 1, len(frames)):
        frame = frames[pos]
        node = proposed.get(frame)
        if node is None or not _x4_synthetic(node):
            break
        alpha = (node.timestamp - rescue.timestamp) / total_dt
        alpha = max(0.0, min(1.0, alpha))
        proposed[frame] = replace(
            node,
            center_x=(1.0 - alpha) * rescue.center_x + alpha * right_anchor.center_x,
            center_y=(1.0 - alpha) * rescue.center_y + alpha * right_anchor.center_y,
            short_side=(1.0 - alpha) * rescue.short_side + alpha * right_anchor.short_side,
            origin=f"{node.origin}+X4_BIDIRECTIONAL_RESCUE_REFLOW",
        )
        reflowed.append(int(frame))
    return reflowed


def _rescue_direct_candidates_between_synthetic_neighbors(
    proposed: dict[int, TrajectoryNode | None],
    frames: list[int],
    pools: dict[int, list[TrajectoryNode]],
    x3_by_frame: dict[int, dict[str, Any]],
    interaction_guard_records: list[dict[str, Any]],
    config: TrajectoryKinematicConfig,
) -> tuple[dict[int, TrajectoryNode], list[dict[str, Any]], list[int]]:
    """Reselect a real detector candidate when a direct point is sandwiched by X4 uncertainty.

    A post-release collision can defeat a one-sided constant-motion beam: the
    incoming branch predicts a false continuation, while a later direct anchor
    proves that another same-frame detector candidate was the plausible ball.
    V0.7 uses only existing detector candidates and both outer direct anchors.
    It never fabricates a direct observation.
    """
    rescued: dict[int, TrajectoryNode] = {}
    records: list[dict[str, Any]] = []
    reflowed_frames: list[int] = []
    if len(frames) < 5:
        return rescued, records, reflowed_frames

    protected = {
        int(frame)
        for record in interaction_guard_records
        if record.get("reason") in {
            "ARRIVAL_CONDITIONED_INTERACTION_EVENT_GUARD",
            "ARRIVAL_CONDITIONED_INTERACTION_PRE_ROLL",
        }
        for frame in record.get("frames") or []
    }
    frame_to_pos = {frame: index for index, frame in enumerate(frames)}
    anchor_horizon = config.max_missing_gap_frames + 1

    for frame in frames:
        current = proposed.get(frame)
        if current is None or not current.direct or frame in protected:
            continue
        if str((x3_by_frame.get(frame) or {}).get("state") or "") not in {"FREE_FLIGHT", "NEAR_RIM"}:
            continue
        pos = frame_to_pos[frame]
        if pos <= 0 or pos >= len(frames) - 1:
            continue
        left_near = proposed.get(frames[pos - 1])
        right_near = proposed.get(frames[pos + 1])
        if not (_x4_synthetic(left_near) and _x4_synthetic(right_near)):
            continue

        left_anchor: TrajectoryNode | None = None
        right_anchor: TrajectoryNode | None = None
        for delta in range(2, anchor_horizon + 1):
            j = pos - delta
            if j >= 0:
                candidate = proposed.get(frames[j])
                if candidate is not None and candidate.direct:
                    left_anchor = candidate
                    break
        for delta in range(2, anchor_horizon + 1):
            j = pos + delta
            if j < len(frames):
                candidate = proposed.get(frames[j])
                if candidate is not None and candidate.direct:
                    right_anchor = candidate
                    break
        if left_anchor is None or right_anchor is None:
            continue

        current_residual = _anchor_chord_residual_short_sides(current, left_anchor, right_anchor)
        # The selected direct point must itself be grossly inconsistent with
        # the two-sided short-horizon chord before X4 is allowed to revisit it.
        if current_residual < config.second_order_scale_short_sides:
            continue

        current_evidence = _candidate_evidence(current)
        viable: list[tuple[float, float, TrajectoryNode]] = []
        for candidate in pools.get(frame, []):
            if not candidate.direct or _same_position(candidate, current):
                continue
            if not _hard_reachable_nodes(left_anchor, candidate):
                continue
            if not _hard_reachable_nodes(candidate, right_anchor):
                continue
            residual = _anchor_chord_residual_short_sides(candidate, left_anchor, right_anchor)
            if residual > config.second_order_scale_short_sides:
                continue
            evidence = _candidate_evidence(candidate)
            if evidence + config.x3_keep_bonus < current_evidence:
                continue
            if current_residual - residual < config.publish_min_kinematic_gain:
                continue
            viable.append((residual, -evidence, candidate))

        if not viable:
            continue
        viable.sort(key=lambda item: (item[0], item[1]))
        best_residual, _, best = viable[0]
        rescued_node = replace(
            best,
            is_x3_selected=False,
            origin="X4_BIDIRECTIONAL_CANDIDATE_RESCUE",
        )
        proposed[frame] = rescued_node
        rescued[frame] = rescued_node
        reflowed = _reflow_forward_synthetic_run(
            proposed, frames, pos, rescued_node, right_anchor
        )
        reflowed_frames.extend(reflowed)
        records.append({
            "frames": [int(frame)],
            "reason": "BIDIRECTIONAL_SYNTHETIC_SANDWICH_CANDIDATE_RESCUE",
            "from_observation_id": current.observation_id,
            "to_observation_id": rescued_node.observation_id,
            "left_direct_anchor_frame": int(left_anchor.frame_index),
            "right_direct_anchor_frame": int(right_anchor.frame_index),
            "current_anchor_chord_residual_short_sides": round(float(current_residual), 6),
            "rescued_anchor_chord_residual_short_sides": round(float(best_residual), 6),
            "current_candidate_evidence": round(float(current_evidence), 6),
            "rescued_candidate_evidence": round(float(_candidate_evidence(rescued_node)), 6),
            "forward_reflow_frames": reflowed,
        })

    return rescued, records, sorted(set(reflowed_frames))

def _arrival_conditioned_interaction_guard(
    *,
    first: TrajectoryNode,
    left: TrajectoryNode,
    previous: TrajectoryNode | None,
    static_support: dict[tuple[int, str | None, int, int], int],
    config: TrajectoryKinematicConfig,
) -> dict[str, float] | None:
    """Protect a real ball as it enters a persistent interaction locus.

    A rim/backboard/net contact can create a genuine image-space acceleration
    discontinuity. X4 must stop applying ordinary free-flight outlier
    smoothing once a moving direct track arrives smoothly at a locus that is
    independently persistent in the candidate pool. The guard is deliberately
    arrival-conditioned: a premature snap to a static distractor does not
    qualify because its second-order arrival residual is large.
    """
    if previous is None or not previous.direct or not left.direct or not first.direct:
        return None

    static_frames = max(
        _static_support_for(left, static_support),
        _static_support_for(first, static_support),
    )
    if static_frames < 2 * config.static_cluster_min_frames:
        return None

    metrics = _second_order_metrics(previous, left, first, config)
    if max(
        metrics["incoming_speed_short_sides_per_frame"],
        metrics["outgoing_speed_short_sides_per_frame"],
    ) < 0.5 * config.static_lock_expected_motion_short_sides:
        return None
    if metrics["second_order_residual_short_sides"] > config.second_order_scale_short_sides:
        return None

    return {
        "static_support_frames": float(static_frames),
        "arrival_residual_short_sides": float(metrics["second_order_residual_short_sides"]),
        "incoming_speed_short_sides_per_frame": float(metrics["incoming_speed_short_sides_per_frame"]),
        "outgoing_speed_short_sides_per_frame": float(metrics["outgoing_speed_short_sides_per_frame"]),
        "arrival_direction_score": float(metrics["direction_score"]),
    }


def _quarantine_short_kinematic_outliers(
    proposed: dict[int, TrajectoryNode | None],
    frames: list[int],
    x3_by_frame: dict[int, dict[str, Any]],
    config: TrajectoryKinematicConfig,
    *,
    prefix_context: list[TrajectoryNode] | None = None,
    static_support: dict[tuple[int, str | None, int, int], int] | None = None,
) -> tuple[dict[int, TrajectoryNode], list[dict[str, Any]], list[dict[str, Any]]]:
    """Replace short impossible direct runs with provenance-marked interpolation.

    This is a robust-tracking outlier quarantine, not detector hallucination.
    It only operates inside ordinary FREE_FLIGHT, requires direct observations
    on both sides, and publishes synthetic positions as non-direct evidence.
    The trigger is dimensionless local motion inconsistency: a short run must
    materially stall/jump relative to the enclosing chord or deviate from that
    chord by a substantial fraction of a ball short side.
    """
    generated: dict[int, TrajectoryNode] = {}
    records: list[dict[str, Any]] = []
    interaction_guard_records: list[dict[str, Any]] = []
    interaction_guard_seen: set[tuple[int, ...]] = set()
    interaction_guard_frames: set[int] = set()
    support = static_support or {}
    if len(frames) < 4:
        return generated, records, interaction_guard_records

    occupied: set[int] = set()
    guard_occupied: set[int] = set()
    candidates: list[tuple[float, int, int, dict[int, TrajectoryNode], dict[str, Any]]] = []
    prefix = list(prefix_context or [])

    for gap_len in range(1, config.max_kinematic_outlier_gap_frames + 1):
        for start in range(0, len(frames) - gap_len):
            span = frames[start : start + gap_len]
            right_frame = frames[start + gap_len]
            left = proposed.get(frames[start - 1]) if start > 0 else (prefix[-1] if prefix else None)
            left_frame = left.frame_index if left is not None else None
            if right_frame != span[-1] + 1 or left_frame != span[0] - 1:
                continue
            if any(str((x3_by_frame.get(frame) or {}).get("state") or "") != "FREE_FLIGHT" for frame in span):
                continue

            right = proposed.get(right_frame)
            current = [proposed.get(frame) for frame in span]
            if left is None or right is None or not left.direct or not right.direct:
                continue
            if any(node is None or not node.direct for node in current):
                continue

            previous: TrajectoryNode | None = None
            if start >= 2:
                previous = proposed.get(frames[start - 2])
            elif start == 1:
                previous = prefix[-1] if prefix else None
            elif start == 0 and len(prefix) >= 2:
                previous = prefix[-2]

            interaction = _arrival_conditioned_interaction_guard(
                first=current[0],
                left=left,
                previous=previous,
                static_support=support,
                config=config,
            )
            if interaction is not None:
                key = tuple(span)
                if key not in interaction_guard_seen:
                    interaction_guard_seen.add(key)
                    interaction_guard_frames.update(span)
                    interaction_guard_records.append({
                        "frames": list(span),
                        "reason": "ARRIVAL_CONDITIONED_INTERACTION_EVENT_GUARD",
                        **{name: round(float(value), 6) for name, value in interaction.items()},
                    })
                continue

            scale_values = [left.short_side, right.short_side] + [node.short_side for node in current if node is not None]
            scale = max(float(np.median(scale_values)), 1.0)
            chord = hypot(right.center_x - left.center_x, right.center_y - left.center_y)
            expected_step_ss = chord / max(gap_len + 1, 1) / scale
            if expected_step_ss < config.outlier_bridge_min_expected_step_short_sides:
                continue

            sequence = [left] + [node for node in current if node is not None] + [right]
            step_ratios: list[float] = []
            for a, b in zip(sequence, sequence[1:]):
                step_ss = hypot(b.center_x - a.center_x, b.center_y - a.center_y) / scale
                step_ratios.append(step_ss / max(expected_step_ss, 1e-6))

            bridge = {frame: _interpolated_outlier_node(frame, left, right) for frame in span}
            residuals = [
                hypot(current[i].center_x - bridge[frame].center_x, current[i].center_y - bridge[frame].center_y) / scale
                for i, frame in enumerate(span)
                if current[i] is not None
            ]
            max_residual = max(residuals, default=0.0)
            ratio_trigger = (
                min(step_ratios, default=1.0) <= config.outlier_bridge_min_step_ratio
                or max(step_ratios, default=1.0) >= config.outlier_bridge_max_step_ratio
            )
            residual_trigger = max_residual >= config.outlier_bridge_min_residual_short_sides
            if not (ratio_trigger or residual_trigger):
                continue

            context_start = max(0, start - config.publish_context_frames)
            context_end = min(len(frames), start + gap_len + config.publish_context_frames + 1)
            context_frames = frames[context_start:context_end]
            prefix_nodes: list[TrajectoryNode] = []
            if context_start == 0 and prefix:
                prefix_nodes = prefix[-config.publish_context_frames :]
            baseline_nodes = prefix_nodes + [proposed.get(frame) for frame in context_frames]
            bridged_nodes = prefix_nodes + [bridge.get(frame, proposed.get(frame)) for frame in context_frames]
            baseline_cost = _trajectory_violation(baseline_nodes, config)
            bridged_cost = _trajectory_violation(bridged_nodes, config)
            gain = baseline_cost - bridged_cost
            if gain < config.publish_min_kinematic_gain:
                continue

            record = {
                "frames": list(span),
                "reason": "SHORT_DIRECT_KINEMATIC_OUTLIER_QUARANTINE",
                "expected_step_short_sides": round(float(expected_step_ss), 6),
                "min_step_ratio": round(float(min(step_ratios)), 6),
                "max_step_ratio": round(float(max(step_ratios)), 6),
                "max_bridge_residual_short_sides": round(float(max_residual), 6),
                "baseline_kinematic_cost": round(float(baseline_cost), 6),
                "bridged_kinematic_cost": round(float(bridged_cost), 6),
                "kinematic_gain": round(float(gain), 6),
            }
            candidates.append((gain, start, gap_len, bridge, record))

    # Interaction pre-roll: once a genuine arrival/contact event has been
    # discovered, protect the preceding approach interval that can influence
    # a short-quarantine publication score.  The horizon is derived from the
    # maximum quarantine span plus its publication context, so an event-driven
    # kinematic discontinuity cannot make the optimizer keep creeping the
    # quarantine earlier ([136,137] -> [135,136] -> ...). This is not a generic
    # smoothing exemption: it only exists after the arrival-conditioned
    # persistent-locus guard has independently fired.
    pre_roll_frames: set[int] = set()
    frame_set = set(frames)
    pre_roll_horizon = config.max_kinematic_outlier_gap_frames + config.publish_context_frames
    for guarded_frame in sorted(interaction_guard_frames):
        for delta in range(1, pre_roll_horizon + 1):
            frame = guarded_frame - delta
            if frame not in frame_set:
                continue
            if str((x3_by_frame.get(frame) or {}).get("state") or "") != "FREE_FLIGHT":
                continue
            pre_roll_frames.add(frame)
    pre_roll_frames.difference_update(interaction_guard_frames)
    if pre_roll_frames:
        ordered = sorted(pre_roll_frames)
        segments: list[list[int]] = []
        for frame in ordered:
            if not segments or frame != segments[-1][-1] + 1:
                segments.append([frame])
            else:
                segments[-1].append(frame)
        for segment in segments:
            interaction_guard_records.append({
                "frames": segment,
                "reason": "ARRIVAL_CONDITIONED_INTERACTION_PRE_ROLL",
                "lookback_frames": int(pre_roll_horizon),
            })
        interaction_guard_frames.update(pre_roll_frames)

    # Minimum intervention: prefer kinematic gain per synthesized frame,
    # then the shorter span. A single bad direct point must not drag an
    # adjacent good direct point into quarantine merely because the 2-frame
    # bridge has a slightly larger total gain.
    candidates.sort(key=lambda item: (-(item[0] / max(item[2], 1)), item[2], -item[0], item[1]))
    for _, _, _, bridge, record in candidates:
        span = set(bridge)
        # Event protection has precedence over any overlapping outlier bridge.
        # Guard discovery happens across all candidate spans before publication,
        # so a wider 2-frame quarantine cannot smuggle a guarded contact frame
        # through merely because its first frame was not itself event-guarded.
        if span & interaction_guard_frames:
            continue
        if span & guard_occupied:
            continue
        for frame, node in bridge.items():
            proposed[frame] = node
            generated[frame] = node
        occupied.update(span)
        guard_occupied.update(range(min(span) - 1, max(span) + 2))
        records.append(record)

    records.sort(key=lambda record: record["frames"][0])
    interaction_guard_records.sort(key=lambda record: (record["frames"][0], len(record["frames"])))
    return generated, records, interaction_guard_records


def _publish_segments(
    frames: list[int],
    proposed: dict[int, TrajectoryNode | None],
    baseline: dict[int, TrajectoryNode | None],
    config: TrajectoryKinematicConfig,
    *,
    prefix_context: list[TrajectoryNode] | None = None,
) -> tuple[set[int], list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: set[int] = set()
    accepted_segments: list[dict[str, Any]] = []
    rejected_segments: list[dict[str, Any]] = []
    frame_to_pos = {frame: index for index, frame in enumerate(frames)}
    prefix = list(prefix_context or [])

    for segment in _divergence_segments(frames, proposed, baseline):
        start_pos = max(0, frame_to_pos[segment[0]] - config.publish_context_frames)
        end_pos = min(len(frames), frame_to_pos[segment[-1]] + config.publish_context_frames + 1)
        context_frames = frames[start_pos:end_pos]
        prefix_nodes: list[TrajectoryNode] = []
        if start_pos == 0 and prefix:
            prefix_nodes = prefix[-config.publish_context_frames :]
        proposed_nodes = prefix_nodes + [proposed.get(frame) for frame in context_frames]
        baseline_nodes = prefix_nodes + [baseline.get(frame) for frame in context_frames]
        proposed_cost = _trajectory_violation(proposed_nodes, config)
        baseline_cost = _trajectory_violation(baseline_nodes, config)
        gain = baseline_cost - proposed_cost

        segment_nodes = [proposed.get(frame) for frame in segment]
        direct_count = sum(node is not None and node.direct for node in segment_nodes)
        direct_fraction = direct_count / max(len(segment_nodes), 1)
        # A short interpolated hole is publishable only when it is enclosed by
        # direct proposed observations; interpolation itself is never counted
        # as direct evidence.
        left = proposed.get(segment[0] - 1)
        if left is None and segment[0] == frames[0] and prefix:
            left = prefix[-1]
        right = proposed.get(segment[-1] + 1)
        bounded_by_direct = left is not None and right is not None and left.direct and right.direct
        static_island_count = sum(
            node is not None and node.observation_type == "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE"
            for node in segment_nodes
        )
        static_island_bridge_ok = (
            direct_count == 0
            and static_island_count == 1
            and len(segment) <= 2 * config.max_missing_gap_frames - 1
            and bounded_by_direct
            and all(_x4_synthetic(node) for node in segment_nodes)
        )
        bidirectional_rescue_count = sum(
            node is not None and node.origin == "X4_BIDIRECTIONAL_CANDIDATE_RESCUE"
            for node in segment_nodes
        )
        bidirectional_rescue_bridge_ok = (
            bidirectional_rescue_count == 1
            and direct_count >= 1
            and len(segment) <= 2 * config.max_missing_gap_frames - 1
            and bounded_by_direct
            and all(node is not None and (node.direct or _x4_synthetic(node)) for node in segment_nodes)
        )
        evidence_ok = (
            direct_count >= config.publish_min_direct_support
            and direct_fraction >= config.publish_min_direct_fraction
        ) or (
            direct_count == 0
            and len(segment) <= config.max_missing_gap_frames
            and bounded_by_direct
        ) or static_island_bridge_ok or bidirectional_rescue_bridge_ok
        accept = evidence_ok and gain >= config.publish_min_kinematic_gain
        record = {
            "frames": segment,
            "baseline_kinematic_cost": round(baseline_cost, 6),
            "proposed_kinematic_cost": round(proposed_cost, 6),
            "kinematic_gain": round(gain, 6),
            "direct_support_count": int(direct_count),
            "direct_support_fraction": round(direct_fraction, 6),
            "bounded_by_direct": bool(bounded_by_direct),
            "bidirectional_candidate_rescue_count": int(bidirectional_rescue_count),
        }
        if accept:
            accepted.update(segment)
            record["decision"] = "ACCEPTED_TRAJECTORY_GAIN"
            accepted_segments.append(record)
        else:
            record["decision"] = "REJECTED_INSUFFICIENT_TRAJECTORY_GAIN_OR_EVIDENCE"
            rejected_segments.append(record)
    return accepted, accepted_segments, rejected_segments


def _item_from_node(
    frame: int,
    node: TrajectoryNode,
    x3_item: dict[str, Any],
    diagnostics: dict[str, Any] | None,
) -> dict[str, Any]:
    if node.observation_type in {
        "INTERPOLATED_X4_KINEMATIC_GAP",
        "INTERPOLATED_X4_KINEMATIC_OUTLIER",
        "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE",
    }:
        return {
            **x3_item,
            "frame_index": frame,
            "timestamp": node.timestamp,
            "observation_type": node.observation_type,
            "decision_status": "SELECTED",
            "observation_id": None,
            "center_x_px": round(node.center_x, 4),
            "center_y_px": round(node.center_y, 4),
            "apparent_short_side_px": round(node.short_side, 4),
            "raw_confidence": None,
            "detector_score": None,
            "sources": [],
            "selection_origin": (
                "X4_TRAJECTORY_KINEMATIC_STATIC_ISLAND_QUARANTINE"
                if node.observation_type == "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE"
                else "X4_TRAJECTORY_KINEMATIC_OUTLIER_QUARANTINE"
                if node.observation_type == "INTERPOLATED_X4_KINEMATIC_OUTLIER"
                else "X4_TRAJECTORY_KINEMATIC_INTERPOLATION"
            ),
            "override_confirmation": (
                "X4_STATIC_ISLAND_QUARANTINE"
                if node.observation_type == "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE"
                else "X4_KINEMATIC_OUTLIER_QUARANTINE"
                if node.observation_type == "INTERPOLATED_X4_KINEMATIC_OUTLIER"
                else "X4_SHORT_KINEMATIC_GAP"
            ),
            "x4_kinematic": diagnostics,
        }
    return {
        **x3_item,
        "frame_index": frame,
        "timestamp": node.timestamp,
        "observation_type": (
            "OBSERVED_MULTI_EYE"
            if len(node.sources) > 1
            else "OBSERVED_LOW_CONF_RESCUED"
            if node.raw_confidence < 0.25
            else "OBSERVED_SINGLE_EYE"
        ),
        "decision_status": "SELECTED",
        "observation_id": node.observation_id,
        "center_x_px": round(node.center_x, 4),
        "center_y_px": round(node.center_y, 4),
        "apparent_short_side_px": round(node.short_side, 4),
        "raw_confidence": round(node.raw_confidence, 6),
        "detector_score": round(node.detector_score, 6),
        "sources": list(node.sources),
        "selection_origin": (
            "X4_TRAJECTORY_KINEMATIC_CANDIDATE_RESCUE"
            if node.origin == "X4_BIDIRECTIONAL_CANDIDATE_RESCUE"
            else "X4_TRAJECTORY_KINEMATIC_OVERRIDE"
        ),
        "override_confirmation": (
            "X4_BIDIRECTIONAL_CANDIDATE_RESCUE"
            if node.origin == "X4_BIDIRECTIONAL_CANDIDATE_RESCUE"
            else "X4_GLOBAL_KINEMATIC_PATH"
        ),
        "x4_kinematic": diagnostics,
    }


def run_trajectory_kinematic_identity(
    x1_payload: dict[str, Any],
    x2_payload: dict[str, Any],
    x3_payload: dict[str, Any],
    config: TrajectoryKinematicConfig = TrajectoryKinematicConfig(),
) -> dict[str, Any]:
    """Refine X3 using whole-flight image-space kinematics.

    X4 does not invent detector evidence.  It uses the existing multi-eye
    candidate pool, release-rooted X3 direct observations, second-order motion,
    and a static-locus risk model.  When a better candidate path is not
    trajectory-level superior, X3 is preserved.
    """
    benchmark_id = x3_payload.get("benchmark_id")
    for name, payload in (("X1", x1_payload), ("X2", x2_payload)):
        other = payload.get("benchmark_id")
        if benchmark_id is not None and other is not None and other != benchmark_id:
            raise ValueError(f"{name} benchmark mismatch: {other} != {benchmark_id}")

    x3_track = list(x3_payload.get("track") or [])
    x3_map = _x3_by_frame(x3_payload)
    human_ball = x2_payload.get("human_ball_release") or {}
    strict_release = (human_ball.get("strict_release") or {}).get("frame")
    if strict_release is None:
        return {
            "contract_version": CONTRACT_VERSION,
            "benchmark_id": benchmark_id,
            "source_video_sha256": x3_payload.get("source_video_sha256"),
            "status": "ABSTAINED_NO_STRICT_RELEASE",
            "method": {"name": "Trajectory-Level Kinematic Identity V0.7", "config": asdict(config)},
            "seed_prior": {"status": "UNAVAILABLE"},
            "summary": {
                "changed_from_x3_frame_count": 0,
                "accepted_correction_segment_count": 0,
                "rejected_correction_segment_count": 0,
                "reason": "strict release unavailable",
            },
            "track": x3_track,
        }
    strict_release = int(strict_release)

    prior = _fit_release_seed_prior(x3_track, strict_release, config)
    if prior is None:
        return {
            "contract_version": CONTRACT_VERSION,
            "benchmark_id": benchmark_id,
            "source_video_sha256": x3_payload.get("source_video_sha256"),
            "status": "ABSTAINED_NO_RELEASE_SEED",
            "method": {"name": "Trajectory-Level Kinematic Identity V0.7", "config": asdict(config)},
            "seed_prior": {"status": "UNAVAILABLE"},
            "summary": {
                "changed_from_x3_frame_count": 0,
                "accepted_correction_segment_count": 0,
                "rejected_correction_segment_count": 0,
                "reason": "insufficient independent/direct release-rooted seed",
            },
            "track": x3_track,
        }

    pools = _candidate_pools(x1_payload, x3_payload, config)
    seed_end_frame = int(prior["seed_end_frame"])
    seed_end_time = float(prior["seed_end_time"])
    all_frames = sorted(frame for frame in x3_map if frame > strict_release)
    optimize_frames = [
        frame
        for frame in all_frames
        if frame > seed_end_frame
        and (float((x3_map[frame].get("timestamp") if x3_map[frame].get("timestamp") is not None else frame / 30.0)) - seed_end_time)
        <= config.optimize_max_seconds
    ]

    if not optimize_frames:
        return {
            "contract_version": CONTRACT_VERSION,
            "benchmark_id": benchmark_id,
            "source_video_sha256": x3_payload.get("source_video_sha256"),
            "status": "AVAILABLE_NO_POST_SEED_FRAMES",
            "method": {"name": "Trajectory-Level Kinematic Identity V0.7", "config": asdict(config)},
            "seed_prior": {
                "status": "AVAILABLE",
                "support_frames": prior["support_frames"],
                "support_count": prior["support_count"],
                "support_source": prior["support_source"],
            },
            "summary": {
                "changed_from_x3_frame_count": 0,
                "accepted_correction_segment_count": 0,
                "rejected_correction_segment_count": 0,
            },
            "track": x3_track,
        }

    support = _stationary_support(pools, optimize_frames, config)

    seed_frames = sorted(int(frame) for frame in prior["support_frames"])
    seed_nodes = [_node_from_x3_item(x3_map[frame]) for frame in seed_frames]
    seed_nodes = [node for node in seed_nodes if node is not None]
    if len(seed_nodes) < config.seed_min_direct_points:
        raise RuntimeError("seed prior and seed-node extraction disagree")
    initial = _BeamState(
        score=0.0,
        path=[],
        missing_run=0,
        last_observation=seed_nodes[-1],
        previous_observation=seed_nodes[-2] if len(seed_nodes) >= 2 else None,
    )
    beam = [initial]
    component_cache: dict[tuple[int, str | None, int, int], dict[str, float]] = {}

    for frame in optimize_frames:
        options = list(pools.get(frame, []))
        next_beam: list[_BeamState] = []
        near_rim = str(x3_map[frame].get("state") or "") == "NEAR_RIM"
        for state in beam:
            for node in options:
                result = _node_increment(state, node, prior, support, config, near_rim=near_rim)
                if result is None:
                    continue
                increment, diagnostics = result
                nxt = _copy_beam(state)
                nxt.score += increment
                nxt.path.append(node)
                nxt.missing_run = 0
                nxt.previous_observation = nxt.last_observation
                nxt.last_observation = node
                next_beam.append(nxt)
                key = (frame, node.observation_id, int(round(node.center_x * 10)), int(round(node.center_y * 10)))
                component_cache[key] = diagnostics

            if state.missing_run < config.max_missing_gap_frames:
                nxt = _copy_beam(state)
                nxt.score -= config.missing_penalty * (1.0 + 0.25 * state.missing_run)
                nxt.path.append(None)
                nxt.missing_run += 1
                next_beam.append(nxt)

        if not next_beam:
            # Preserve an explicit missing continuation rather than force an
            # impossible teleport.  The short-gap interpolation layer may later
            # bridge it if direct evidence resumes.
            for state in beam:
                nxt = _copy_beam(state)
                nxt.score -= config.missing_penalty * 1.5
                nxt.path.append(None)
                nxt.missing_run += 1
                next_beam.append(nxt)
        next_beam.sort(key=lambda state: state.score, reverse=True)
        beam = next_beam[: config.beam_width]

    best = beam[0]
    proposed = {frame: node for frame, node in zip(optimize_frames, best.path)}
    generated_outliers, outlier_records, interaction_guard_records = _quarantine_short_kinematic_outliers(
        proposed,
        optimize_frames,
        x3_map,
        config,
        prefix_context=seed_nodes[-config.publish_context_frames :],
        static_support=support,
    )
    generated_interp = _interpolate_short_missing(proposed, optimize_frames, config)
    rescued_candidates, candidate_rescue_records, candidate_rescue_reflow_frames = (
        _rescue_direct_candidates_between_synthetic_neighbors(
            proposed,
            optimize_frames,
            pools,
            x3_map,
            interaction_guard_records,
            config,
        )
    )
    generated_static_islands, static_island_records = _quarantine_isolated_static_direct_islands(
        proposed,
        optimize_frames,
        x3_map,
        support,
        interaction_guard_records,
        config,
    )
    baseline = {frame: _node_from_x3_item(x3_map[frame]) for frame in optimize_frames}
    accepted_frames, accepted_segments, rejected_segments = _publish_segments(
        optimize_frames,
        proposed,
        baseline,
        config,
        prefix_context=seed_nodes[-config.publish_context_frames :],
    )

    timeline: list[dict[str, Any]] = []
    changed = 0
    static_risk_frames: list[int] = []
    for item in x3_track:
        frame = int(item["frame_index"])
        if frame not in accepted_frames:
            copied = dict(item)
            copied["x4_kinematic"] = None
            timeline.append(copied)
            continue
        node = proposed.get(frame)
        if node is None:
            copied = dict(item)
            copied["x4_kinematic"] = {"reason": "accepted segment had no publishable point; preserved X3"}
            timeline.append(copied)
            continue
        key = (frame, node.observation_id, int(round(node.center_x * 10)), int(round(node.center_y * 10)))
        diagnostics = dict(component_cache.get(key) or {})
        if frame in generated_interp:
            diagnostics["interpolated"] = 1.0
        if frame in generated_outliers:
            diagnostics["kinematic_outlier_quarantined"] = 1.0
        if frame in generated_static_islands:
            diagnostics["static_island_quarantined"] = 1.0
        if frame in rescued_candidates:
            diagnostics["bidirectional_candidate_rescued"] = 1.0
        if frame in candidate_rescue_reflow_frames:
            diagnostics["bidirectional_rescue_reflowed"] = 1.0
        if diagnostics.get("static_lock_risk", 0.0) > 0.0:
            static_risk_frames.append(frame)
        timeline.append(_item_from_node(frame, node, item, diagnostics))
        if not _same_position(node, baseline.get(frame)):
            changed += 1

    # Whole optimized-window comparison is reported for audit even though
    # publication remains segment-gated.
    published_nodes = [_node_from_x3_item(item) for item in timeline if int(item["frame_index"]) in optimize_frames]
    baseline_nodes = [baseline.get(frame) for frame in optimize_frames]
    baseline_cost = _trajectory_violation(baseline_nodes, config)
    published_cost = _trajectory_violation(published_nodes, config)

    return {
        "contract_version": CONTRACT_VERSION,
        "benchmark_id": benchmark_id,
        "source_video_sha256": x3_payload.get("source_video_sha256"),
        "status": "AVAILABLE",
        "method": {
            "name": "Trajectory-Level Kinematic Basketball Identity V0.7",
            "causal": False,
            "uses_future_frames": True,
            "components": [
                "release-rooted causal minimum direct X3 seed",
                "global post-release candidate beam search",
                "second-order image-space motion continuity",
                "speed-magnitude and direction preservation",
                "decaying release-seed quadratic corridor",
                "static-locus lock risk with smooth-arrival waiver",
                "hard no-teleport edge gating",
                "short provenance-marked interpolation only across missing beam gaps",
                "short direct kinematic-outlier quarantine bounded by direct FREE_FLIGHT support",
                "arrival-conditioned persistent-locus interaction guard for genuine rim/backboard/net events",
                "interaction-event pre-roll protection derived from short-quarantine span plus publication context",
                "minimum-intervention preference for fewer synthesized frames",
                "isolated persistent-static direct-island quarantine inside already-synthetic short bridges",
                "bidirectional same-frame detector-candidate rescue inside a synthetic sandwich",
                "forward-only synthetic reflow after a direct candidate rescue",
                "segment-level publication only after kinematic gain and direct-evidence checks",
            ],
            "measurement_policy": "image-space identity refinement only; no metric gravity or release-state claim",
            "interpolation_policy": "INTERPOLATED_X4_KINEMATIC_GAP, INTERPOLATED_X4_KINEMATIC_OUTLIER, and INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE never count as direct detector evidence",
            "canonical_tuning_policy": "TEST01_TEST02_TEST03_TEST04_REGRESSION_ONLY_NO_PARAMETER_TUNING",
            "config": asdict(config),
        },
        "seed_prior": {
            "status": "AVAILABLE",
            "support_frames": prior["support_frames"],
            "support_count": prior["support_count"],
            "eligible_frames": prior.get("eligible_frames", prior["support_frames"]),
            "quarantined_tail_frames": prior.get("quarantined_tail_frames", []),
            "seed_end_frame": seed_end_frame,
            "support_source": prior["support_source"],
        },
        "optimization": {
            "start_frame": optimize_frames[0],
            "end_frame": optimize_frames[-1],
            "frame_count": len(optimize_frames),
            "best_path_score": round(float(best.score), 6),
            "runner_up_path_score": round(float(beam[1].score), 6) if len(beam) > 1 else None,
            "baseline_kinematic_cost": round(float(baseline_cost), 6),
            "published_kinematic_cost": round(float(published_cost), 6),
            "published_kinematic_gain": round(float(baseline_cost - published_cost), 6),
        },
        "correction_diagnostics": {
            "accepted_segments": accepted_segments,
            "rejected_segments": rejected_segments,
            "interpolated_frames": sorted(int(frame) for frame in generated_interp if frame in accepted_frames),
            "kinematic_outlier_quarantine_frames": sorted(int(frame) for frame in generated_outliers if frame in accepted_frames),
            "kinematic_outlier_quarantine_records": outlier_records,
            "bidirectional_candidate_rescue_frames": sorted(int(frame) for frame in rescued_candidates if frame in accepted_frames),
            "bidirectional_candidate_rescue_records": candidate_rescue_records,
            "bidirectional_candidate_rescue_reflow_frames": sorted(
                int(frame) for frame in candidate_rescue_reflow_frames if frame in accepted_frames
            ),
            "static_island_quarantine_frames": sorted(int(frame) for frame in generated_static_islands if frame in accepted_frames),
            "static_island_quarantine_records": static_island_records,
            "interaction_event_guard_frames": sorted({
                int(frame)
                for record in interaction_guard_records
                if record.get("reason") == "ARRIVAL_CONDITIONED_INTERACTION_EVENT_GUARD"
                for frame in record.get("frames") or []
            }),
            "interaction_event_pre_roll_frames": sorted({
                int(frame)
                for record in interaction_guard_records
                if record.get("reason") == "ARRIVAL_CONDITIONED_INTERACTION_PRE_ROLL"
                for frame in record.get("frames") or []
            }),
            "interaction_event_guard_records": interaction_guard_records,
            "static_lock_risk_frames": sorted(set(static_risk_frames)),
        },
        "summary": {
            "frame_count": len(timeline),
            "changed_from_x3_frame_count": changed,
            "accepted_correction_segment_count": len(accepted_segments),
            "rejected_correction_segment_count": len(rejected_segments),
            "interpolated_x4_frame_count": sum(
                item.get("observation_type") in {
                    "INTERPOLATED_X4_KINEMATIC_GAP",
                    "INTERPOLATED_X4_KINEMATIC_OUTLIER",
                    "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE",
                }
                for item in timeline
            ),
            "kinematic_outlier_quarantine_frame_count": sum(
                item.get("observation_type") == "INTERPOLATED_X4_KINEMATIC_OUTLIER" for item in timeline
            ),
            "static_island_quarantine_frame_count": sum(
                item.get("observation_type") == "INTERPOLATED_X4_STATIC_ISLAND_QUARANTINE" for item in timeline
            ),
            "bidirectional_candidate_rescue_frame_count": sum(
                int(item.get("frame_index")) in rescued_candidates and int(item.get("frame_index")) in accepted_frames
                for item in timeline
            ),
            "bidirectional_candidate_rescue_reflow_frame_count": sum(
                int(item.get("frame_index")) in set(candidate_rescue_reflow_frames) and int(item.get("frame_index")) in accepted_frames
                for item in timeline
            ),
            "interaction_event_guard_frame_count": len({
                int(frame)
                for record in interaction_guard_records
                if record.get("reason") == "ARRIVAL_CONDITIONED_INTERACTION_EVENT_GUARD"
                for frame in record.get("frames") or []
            }),
            "interaction_event_pre_roll_frame_count": len({
                int(frame)
                for record in interaction_guard_records
                if record.get("reason") == "ARRIVAL_CONDITIONED_INTERACTION_PRE_ROLL"
                for frame in record.get("frames") or []
            }),
            "static_lock_risk_frame_count": len(set(static_risk_frames)),
        },
        "track": timeline,
    }


def trusted_flight_from_x4(
    x4_payload: dict[str, Any],
    strict_release_frame: int | None,
    *,
    minimum_points: int = 10,
    minimum_span_seconds: float = 0.30,
    maximum_span_seconds: float = 0.50,
) -> dict[str, Any]:
    """Re-qualify direct flight support without treating X4 interpolation as data."""
    if strict_release_frame is None:
        return {"status": "INSUFFICIENT_DATA", "point_count": 0, "reason": "strict release unavailable"}
    eligible = [
        item
        for item in x4_payload.get("track") or []
        if int(item["frame_index"]) > int(strict_release_frame)
        and item.get("observation_type") in {"OBSERVED_MULTI_EYE", "OBSERVED_LOW_CONF_RESCUED"}
        and item.get("decision_status") == "SELECTED"
        and item.get("timestamp") is not None
    ]
    if not eligible:
        return {"status": "INSUFFICIENT_DATA", "point_count": 0, "reason": "no eligible direct X4 observations"}
    eligible.sort(key=lambda item: float(item["timestamp"]))

    gaps = [float(eligible[i + 1]["timestamp"]) - float(eligible[i]["timestamp"]) for i in range(len(eligible) - 1)]
    positive = [gap for gap in gaps if gap > 0]
    allowed_gap = max(0.001, float(np.median(positive)) * 2.5) if positive else None
    segments: list[list[dict[str, Any]]] = [[]]
    for item in eligible:
        if segments[-1] and allowed_gap is not None and float(item["timestamp"]) - float(segments[-1][-1]["timestamp"]) > allowed_gap:
            segments.append([])
        segments[-1].append(item)

    for segment in segments:
        for start in range(len(segment)):
            points: list[dict[str, Any]] = []
            for item in segment[start:]:
                if points and float(item["timestamp"]) - float(points[0]["timestamp"]) > maximum_span_seconds + 1e-9:
                    break
                points.append(item)
                span = float(points[-1]["timestamp"]) - float(points[0]["timestamp"])
                if len(points) >= minimum_points and span >= minimum_span_seconds:
                    return {
                        "status": "AVAILABLE",
                        "start_frame": int(points[0]["frame_index"]),
                        "end_frame": int(points[-1]["frame_index"]),
                        "frames": [int(point["frame_index"]) for point in points],
                        "point_count": len(points),
                        "temporal_span_seconds": span,
                        "direct_observations_only": True,
                    }
    return {
        "status": "INSUFFICIENT_DATA",
        "point_count": 0,
        "reason": "no contiguous direct X4 segment met duration/count requirements",
    }
