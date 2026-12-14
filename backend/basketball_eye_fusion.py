from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, hypot, log, sqrt
from typing import Any, Sequence

CONTRACT_VERSION = "P-EYE-TEMPORAL-IDENTITY-FUSION-V0.1"


@dataclass(frozen=True, slots=True)
class FusionConfig:
    product_spatial_grouping: bool = False
    cluster_radius_factor: float = 1.25
    point_cluster_radius_px: float = 24.0
    point_motion_scale_px: float = 80.0
    max_gap_frames: int = 2
    first_step_motion_scale: float = 6.0
    predicted_motion_scale: float = 3.0
    acceleration_scale: float = 4.0
    size_log_scale: float = 0.35
    gap_penalty: float = 0.20
    detector_weight: float = 0.35
    motion_weight: float = 0.35
    size_weight: float = 0.15
    appearance_weight: float = 0.15
    bidirectional_weight: float = 0.25
    multi_eye_bonus: float = 0.08
    low_confidence_rescue_threshold: float = 0.25
    ambiguity_margin: float = 0.06
    max_speed_short_sides_per_second: float = 100.0
    point_speed_gate_px_per_second: float = 4800.0
    fallback_fps_for_gate: float = 30.0
    anchor_raw_confidence: float = 0.50
    anchor_detector_score: float = 0.75
    anchor_min_sources: int = 2


@dataclass(frozen=True, slots=True)
class EyeCandidate:
    frame_index: int
    timestamp: float | None
    source_model: str
    raw_confidence: float
    bbox_xyxy: tuple[float, float, float, float] | None
    center_x: float
    center_y: float
    short_side: float | None
    aspect_ratio: float | None
    appearance: tuple[float, ...] | None = None
    source_payload: str | None = None


@dataclass(frozen=True, slots=True)
class FusedObservation:
    frame_index: int
    timestamp: float | None
    observation_id: str
    bbox_xyxy: tuple[float, float, float, float] | None
    center_x: float
    center_y: float
    short_side: float | None
    aspect_ratio: float | None
    detector_score: float
    raw_confidence: float
    sources: tuple[str, ...]
    members: tuple[EyeCandidate, ...]
    appearance: tuple[float, ...] | None = None


@dataclass(slots=True)
class _TrackState:
    score: float
    path: list[FusedObservation]
    velocity_x: float | None = None
    velocity_y: float | None = None
    anchor_count: int = 0


class FusionContractError(ValueError):
    pass


class DegenerateCandidateError(FusionContractError):
    """A single clipped detector box has no usable image area."""


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _cosine(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.5
    dot = sum(x * y for x, y in zip(a, b))
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(y * y for y in b))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.5
    cosine = dot / (na * nb)
    if all(value >= 0.0 for value in a) and all(value >= 0.0 for value in b):
        return _clamp01(cosine)
    return _clamp01((cosine + 1.0) / 2.0)


def _bbox(raw: Any) -> tuple[float, float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise FusionContractError(f"Expected 4-value bbox, got {raw!r}")
    x1, y1, x2, y2 = map(float, raw)
    if x2 <= x1 or y2 <= y1:
        raise DegenerateCandidateError(f"Invalid bbox ordering: {raw!r}")
    return x1, y1, x2, y2


def _candidate(frame_index: int, timestamp: float | None, det: dict[str, Any], payload_name: str) -> EyeCandidate:
    raw_bbox = det.get("bbox_xyxy", det.get("bbox"))
    parsed_bbox = None
    if raw_bbox is not None:
        parsed_bbox = _bbox(raw_bbox)
    if parsed_bbox is not None:
        x1, y1, x2, y2 = parsed_bbox
        default_cx, default_cy = (x1 + x2) / 2, (y1 + y2) / 2
        width, height = x2 - x1, y2 - y1
        short_side = min(width, height)
        aspect_ratio = width / max(height, 1e-6)
    else:
        default_cx = default_cy = None
        short_side = None
        aspect_ratio = None
    cx_raw = det.get("center_x", det.get("center_x_px", default_cx))
    cy_raw = det.get("center_y", det.get("center_y_px", default_cy))
    if cx_raw is None or cy_raw is None:
        raise FusionContractError("Point-only detections must provide center_x/center_y")
    cx, cy = float(cx_raw), float(cy_raw)
    conf = _clamp01(float(det.get("confidence", det.get("raw_confidence", 0.0))))
    source = str(det.get("source_model") or det.get("source") or payload_name)
    raw_app = det.get("appearance_embedding", det.get("appearance"))
    appearance = None
    if isinstance(raw_app, (list, tuple)):
        try:
            appearance = tuple(float(v) for v in raw_app)
        except (TypeError, ValueError):
            appearance = None
    return EyeCandidate(
        frame_index=frame_index, timestamp=timestamp, source_model=source, raw_confidence=conf,
        bbox_xyxy=parsed_bbox, center_x=cx, center_y=cy, short_side=short_side,
        aspect_ratio=aspect_ratio, appearance=appearance, source_payload=payload_name,
    )


def build_candidate_pool(payloads: Sequence[dict[str, Any]]) -> dict[int, list[EyeCandidate]]:
    if not payloads:
        raise FusionContractError("At least one detector payload is required")
    benchmark_ids = {p.get("benchmark_id") for p in payloads if p.get("benchmark_id")}
    hashes = {p.get("source_video_sha256") for p in payloads if p.get("source_video_sha256")}
    if len(benchmark_ids) > 1 or len(hashes) > 1:
        raise FusionContractError("Detector payloads do not refer to the same held-out video")

    pool: dict[int, list[EyeCandidate]] = {}
    for i, payload in enumerate(payloads):
        model = payload.get("model") or {}
        payload_name = str(model.get("id") or model.get("source_model") or f"eye_{i}")
        frames = payload.get("frames")
        if not isinstance(frames, list):
            raise FusionContractError(f"Payload {payload_name} has no frames list")
        for frame in frames:
            if not isinstance(frame, dict) or "frame_index" not in frame:
                continue
            fi = int(frame["frame_index"])
            ts = float(frame["timestamp"]) if frame.get("timestamp") is not None else None
            detections = frame.get("detections") or frame.get("candidates") or []
            for det in detections:
                if isinstance(det, dict):
                    try:
                        candidate = _candidate(fi, ts, det, payload_name)
                    except DegenerateCandidateError:
                        # Detectors can produce a box clipped flat against an image
                        # edge.  It contains no spatial evidence, but should not
                        # discard every other detector observation for the video.
                        continue
                    pool.setdefault(fi, []).append(candidate)
    return pool


def _weighted(values: list[tuple[float, float]]) -> float:
    total = sum(max(w, 1e-6) for _, w in values)
    return sum(v * max(w, 1e-6) for v, w in values) / max(total, 1e-9)


def _same_object(a: EyeCandidate, b: EyeCandidate, config: FusionConfig) -> bool:
    scales = [value for value in (a.short_side, b.short_side) if value is not None]
    radius = config.point_cluster_radius_px if not scales else config.cluster_radius_factor * max(*scales, 1.0)
    return hypot(a.center_x - b.center_x, a.center_y - b.center_y) <= radius


def _same_product_object(a: EyeCandidate, b: EyeCandidate, config: FusionConfig) -> bool:
    if not _same_object(a, b, config):
        return False
    if a.bbox_xyxy is None or b.bbox_xyxy is None:
        return True
    return (
        a.bbox_xyxy[0] <= b.center_x <= a.bbox_xyxy[2]
        and a.bbox_xyxy[1] <= b.center_y <= a.bbox_xyxy[3]
        and b.bbox_xyxy[0] <= a.center_x <= b.bbox_xyxy[2]
        and b.bbox_xyxy[1] <= a.center_y <= b.bbox_xyxy[3]
    )


def cluster_frame_candidates(candidates: Sequence[EyeCandidate], config: FusionConfig = FusionConfig()) -> list[FusedObservation]:
    clusters: list[list[EyeCandidate]] = []
    for candidate in sorted(candidates, key=lambda x: x.raw_confidence, reverse=True):
        for cluster in clusters:
            matches = (
                all(_same_product_object(candidate, member, config) for member in cluster)
                if config.product_spatial_grouping
                else any(_same_object(candidate, member, config) for member in cluster)
            )
            if matches:
                cluster.append(candidate)
                break
        else:
            clusters.append([candidate])

    result: list[FusedObservation] = []
    for ci, members in enumerate(clusters):
        voters = members
        if config.product_spatial_grouping:
            # Duplicate proposals from one detector are not independent votes.
            representatives = {}
            for member in members:
                representatives.setdefault(member.source_model, member)
            voters = list(representatives.values())
        bbox_members = [m for m in voters if m.bbox_xyxy is not None]
        fused_bbox = None
        if bbox_members:
            coords = [_weighted([(m.bbox_xyxy[j], m.raw_confidence) for m in bbox_members]) for j in range(4)]  # type: ignore[index]
            fused_bbox = tuple(coords)
        cx = _weighted([(m.center_x, m.raw_confidence) for m in voters])
        cy = _weighted([(m.center_y, m.raw_confidence) for m in voters])
        non_prob = 1.0
        for m in voters:
            non_prob *= 1.0 - m.raw_confidence
        sources = tuple(sorted({m.source_model for m in members}))
        detector_score = 1.0 - non_prob
        if len(sources) > 1:
            detector_score = _clamp01(detector_score + config.multi_eye_bonus)
        app_members = [m for m in voters if m.appearance is not None]
        appearance = None
        if app_members:
            dim = len(app_members[0].appearance or ())
            if dim and all(len(m.appearance or ()) == dim for m in app_members):
                appearance = tuple(
                    _weighted([(m.appearance[k], m.raw_confidence) for m in app_members])  # type: ignore[index]
                    for k in range(dim)
                )
        if fused_bbox is not None:
            x1, y1, x2, y2 = fused_bbox
            width, height = x2 - x1, y2 - y1
            short_side = min(width, height)
            aspect_ratio = width / max(height, 1e-6)
        else:
            short_side = None
            aspect_ratio = None
        result.append(
            FusedObservation(
                frame_index=members[0].frame_index,
                timestamp=next((m.timestamp for m in members if m.timestamp is not None), None),
                observation_id=f"f{members[0].frame_index}:c{ci}",
                bbox_xyxy=fused_bbox,
                center_x=cx,
                center_y=cy,
                short_side=short_side,
                aspect_ratio=aspect_ratio,
                detector_score=detector_score,
                raw_confidence=max(m.raw_confidence for m in members),
                sources=sources,
                members=tuple(members),
                appearance=appearance,
            )
        )
    return result


def build_observation_frames(pool: dict[int, list[EyeCandidate]], config: FusionConfig = FusionConfig()) -> dict[int, list[FusedObservation]]:
    return {fi: cluster_frame_candidates(items, config) for fi, items in sorted(pool.items())}



def _is_anchor(obs: FusedObservation, config: FusionConfig) -> bool:
    return (
        obs.raw_confidence >= config.anchor_raw_confidence
        and obs.detector_score >= config.anchor_detector_score
        and len(obs.sources) >= config.anchor_min_sources
    )


def _kinematic_gate(a: FusedObservation, b: FusedObservation, config: FusionConfig) -> bool:
    """Reject single-edge identity jumps that are implausibly large for one basketball.

    The gate is intentionally permissive.  When a measured ball size is available,
    displacement is normalized by apparent ball size; otherwise a conservative
    point-only pixel bound is used.  A rejected edge means "different track
    segment", never an interpolated observation.
    """
    gap = max(1, abs(b.frame_index - a.frame_index))
    displacement = hypot(b.center_x - a.center_x, b.center_y - a.center_y)
    if a.timestamp is not None and b.timestamp is not None and abs(b.timestamp - a.timestamp) > 1e-9:
        dt = abs(b.timestamp - a.timestamp)
    else:
        dt = gap / max(config.fallback_fps_for_gate, 1e-6)
    sizes = [value for value in (a.short_side, b.short_side) if value is not None]
    if sizes:
        scale = max(sum(sizes) / len(sizes), 1.0)
        limit = config.max_speed_short_sides_per_second * scale * dt
    else:
        limit = config.point_speed_gate_px_per_second * dt
    return displacement <= limit

def _transition(a: FusedObservation, b: FusedObservation, config: FusionConfig, vx: float | None = None, vy: float | None = None) -> float:
    if not _kinematic_gate(a, b, config):
        return 0.0
    gap = max(1, abs(b.frame_index - a.frame_index))
    available_scales = [value for value in (a.short_side, b.short_side) if value is not None]
    scale = max(sum(available_scales) / len(available_scales), 1.0) if available_scales else config.point_motion_scale_px
    direction = 1.0 if b.frame_index >= a.frame_index else -1.0
    if vx is None or vy is None:
        displacement = hypot(b.center_x - a.center_x, b.center_y - a.center_y)
        motion = exp(-0.5 * (displacement / (scale * config.first_step_motion_scale * gap)) ** 2)
        accel = 0.5
    else:
        px = a.center_x + vx * gap * direction
        py = a.center_y + vy * gap * direction
        residual = hypot(b.center_x - px, b.center_y - py)
        motion = exp(-0.5 * (residual / (scale * config.predicted_motion_scale * sqrt(gap))) ** 2)
        nvx = (b.center_x - a.center_x) / gap * direction
        nvy = (b.center_y - a.center_y) / gap * direction
        dv = hypot(nvx - vx, nvy - vy)
        accel = exp(-0.5 * (dv / (scale * config.acceleration_scale)) ** 2)
    if a.short_side is None or b.short_side is None:
        size = 0.5
    else:
        size_ratio = max(b.short_side, 1e-6) / max(a.short_side, 1e-6)
        size = exp(-abs(log(size_ratio)) / max(config.size_log_scale, 1e-6))
    app = _cosine(a.appearance, b.appearance)
    motion_term = 0.75 * motion + 0.25 * accel
    total_weight = config.motion_weight + config.size_weight + config.appearance_weight
    return _clamp01((config.motion_weight * motion_term + config.size_weight * size + config.appearance_weight * app) / max(total_weight, 1e-9))


def _directional_support(frames: dict[int, list[FusedObservation]], config: FusionConfig, reverse: bool) -> dict[str, float]:
    indices = sorted(frames, reverse=reverse)
    support: dict[str, float] = {}
    for pos, fi in enumerate(indices):
        for obs in frames[fi]:
            best = 0.0
            for pfi in indices[max(0, pos - config.max_gap_frames - 1):pos]:
                if abs(fi - pfi) > config.max_gap_frames + 1:
                    continue
                for prev in frames[pfi]:
                    if not _kinematic_gate(prev, obs, config):
                        continue
                    best = max(best, _transition(prev, obs, config))
            support[obs.observation_id] = best
    return support


def _node_score(obs: FusedObservation, forward: dict[str, float], backward: dict[str, float], config: FusionConfig) -> float:
    bi = (forward.get(obs.observation_id, 0.0) + backward.get(obs.observation_id, 0.0)) / 2.0
    return (
        config.detector_weight * obs.detector_score
        + config.bidirectional_weight * bi
        + (config.multi_eye_bonus if len(obs.sources) > 1 else 0.0)
    )


def _global_track(frames: dict[int, list[FusedObservation]], forward: dict[str, float], backward: dict[str, float], config: FusionConfig) -> list[FusedObservation]:
    """Select one identity-consistent segment, preferring segments supported by strong anchors.

    V0 could accumulate positive score across an impossible jump because every node
    and transition had non-negative reward.  V0.1 makes impossible edges absent and
    keeps separate anchored/unanchored dynamic-programming states.  If the clip has
    any strong multi-eye anchor, the returned path must contain at least one anchor.
    """
    states: dict[tuple[str, bool], _TrackState] = {}
    best_any: _TrackState | None = None
    best_anchored: _TrackState | None = None
    anchor_available = any(_is_anchor(obs, config) for items in frames.values() for obs in items)

    for fi in sorted(frames):
        for obs in frames[fi]:
            base = _node_score(obs, forward, backward, config)
            obs_anchor = _is_anchor(obs, config)
            starts = {
                obs_anchor: _TrackState(base, [obs], anchor_count=int(obs_anchor)),
            }
            for pfi in range(max(0, fi - config.max_gap_frames - 1), fi):
                for prev in frames.get(pfi, []):
                    if not _kinematic_gate(prev, obs, config):
                        continue
                    gap = fi - pfi
                    for prev_has_anchor in (False, True):
                        ps = states.get((prev.observation_id, prev_has_anchor))
                        if ps is None:
                            continue
                        trans = _transition(prev, obs, config, ps.velocity_x, ps.velocity_y)
                        if trans <= 0.0:
                            continue
                        has_anchor = prev_has_anchor or obs_anchor
                        score = ps.score + base + trans - config.gap_penalty * max(0, gap - 1)
                        nvx = (obs.center_x - prev.center_x) / gap
                        nvy = (obs.center_y - prev.center_y) / gap
                        if ps.velocity_x is not None and ps.velocity_y is not None:
                            nvx = 0.65 * ps.velocity_x + 0.35 * nvx
                            nvy = 0.65 * ps.velocity_y + 0.35 * nvy
                        candidate = _TrackState(
                            score, [*ps.path, obs], nvx, nvy, ps.anchor_count + int(obs_anchor)
                        )
                        current = starts.get(has_anchor)
                        if current is None or candidate.score > current.score:
                            starts[has_anchor] = candidate

            for has_anchor, best in starts.items():
                states[(obs.observation_id, has_anchor)] = best
                if best_any is None or best.score > best_any.score:
                    best_any = best
                if has_anchor and (best_anchored is None or best.score > best_anchored.score):
                    best_anchored = best

    if anchor_available and best_anchored is not None:
        return best_anchored.path
    return best_any.path if best_any else []


def _path_conditioned_candidate_score(
    candidate: FusedObservation,
    prev_selected: FusedObservation | None,
    next_selected: FusedObservation | None,
    forward: dict[str, float],
    backward: dict[str, float],
    config: FusionConfig,
) -> float | None:
    score = _node_score(candidate, forward, backward, config)
    if prev_selected is not None:
        if not _kinematic_gate(prev_selected, candidate, config):
            return None
        score += _transition(prev_selected, candidate, config)
    if next_selected is not None:
        if not _kinematic_gate(candidate, next_selected, config):
            return None
        score += _transition(candidate, next_selected, config)
    return score


def _selected_dict(
    obs: FusedObservation,
    frame_candidates: Sequence[FusedObservation],
    prev_selected: FusedObservation | None,
    next_selected: FusedObservation | None,
    forward: dict[str, float],
    backward: dict[str, float],
    config: FusionConfig,
) -> dict[str, Any]:
    selected_score = _path_conditioned_candidate_score(
        obs, prev_selected, next_selected, forward, backward, config
    )
    if selected_score is None:
        selected_score = _node_score(obs, forward, backward, config)
    runner_scores = []
    for candidate in frame_candidates:
        if candidate.observation_id == obs.observation_id:
            continue
        score = _path_conditioned_candidate_score(
            candidate, prev_selected, next_selected, forward, backward, config
        )
        if score is not None:
            runner_scores.append(score)
    runner = max(runner_scores, default=None)
    ambiguous = runner is not None and selected_score - runner <= config.ambiguity_margin
    if ambiguous:
        kind = "AMBIGUOUS"
    elif len(obs.sources) > 1:
        kind = "OBSERVED_MULTI_EYE"
    elif obs.raw_confidence < config.low_confidence_rescue_threshold:
        kind = "OBSERVED_LOW_CONF_RESCUED"
    else:
        kind = "OBSERVED_SINGLE_EYE"
    return {
        "frame_index": obs.frame_index,
        "timestamp": obs.timestamp,
        "observation_type": kind,
        "observation_id": obs.observation_id,
        "center_x_px": round(obs.center_x, 4),
        "center_y_px": round(obs.center_y, 4),
        "bbox_xyxy": [round(v, 4) for v in obs.bbox_xyxy] if obs.bbox_xyxy is not None else None,
        "apparent_short_side_px": round(obs.short_side, 4) if obs.short_side is not None else None,
        "raw_confidence": round(obs.raw_confidence, 6),
        "detector_score": round(obs.detector_score, 6),
        "sources": list(obs.sources),
        "is_strong_anchor": _is_anchor(obs, config),
        "forward_support": round(forward.get(obs.observation_id, 0.0), 6),
        "backward_support": round(backward.get(obs.observation_id, 0.0), 6),
        "local_fusion_score": round(_node_score(obs, forward, backward, config), 6),
        "path_conditioned_score": round(selected_score, 6),
        "ambiguity_margin_to_runner_up": round(selected_score - runner, 6) if runner is not None else None,
        "evidence": [
            {
                "source": m.source_model,
                "raw_confidence": round(m.raw_confidence, 6),
                "bbox_xyxy": [round(v, 4) for v in m.bbox_xyxy] if m.bbox_xyxy is not None else None,
                "source_payload": m.source_payload,
            }
            for m in obs.members
        ],
    }


def _timeline(selected: Sequence[FusedObservation], frames: dict[int, list[FusedObservation]], forward: dict[str, float], backward: dict[str, float], config: FusionConfig) -> list[dict[str, Any]]:
    if not selected:
        return []
    by_frame = {x.frame_index: x for x in selected}
    observed_indices = sorted(by_frame)
    output: list[dict[str, Any]] = []
    for fi in range(observed_indices[0], observed_indices[-1] + 1):
        obs = by_frame.get(fi)
        if obs is not None:
            prev_selected = by_frame.get(max((i for i in observed_indices if i < fi), default=-1))
            next_selected = by_frame.get(min((i for i in observed_indices if i > fi), default=-1))
            output.append(_selected_dict(obs, frames.get(fi, []), prev_selected, next_selected, forward, backward, config))
            continue
        left = max((i for i in observed_indices if i < fi), default=None)
        right = min((i for i in observed_indices if i > fi), default=None)
        if left is None or right is None or right - left > config.max_gap_frames + 1:
            output.append({"frame_index": fi, "timestamp": None, "observation_type": "MISSING", "center_x_px": None, "center_y_px": None, "bbox_xyxy": None, "sources": [], "evidence": []})
            continue
        a, b = by_frame[left], by_frame[right]
        alpha = (fi - left) / (right - left)
        ts = None
        if a.timestamp is not None and b.timestamp is not None:
            ts = a.timestamp + alpha * (b.timestamp - a.timestamp)
        output.append({
            "frame_index": fi,
            "timestamp": ts,
            "observation_type": "INTERPOLATED",
            "center_x_px": round(a.center_x + alpha * (b.center_x - a.center_x), 4),
            "center_y_px": round(a.center_y + alpha * (b.center_y - a.center_y), 4),
            "bbox_xyxy": None,
            "apparent_short_side_px": (round(a.short_side + alpha * (b.short_side - a.short_side), 4) if a.short_side is not None and b.short_side is not None else None),
            "sources": [],
            "evidence": [],
            "interpolation_bounds": [left, right],
            "warning": "Retrospective interpolation; this is not a detector observation.",
        })
    return output


def run_temporal_identity_fusion(payloads: Sequence[dict[str, Any]], config: FusionConfig = FusionConfig()) -> dict[str, Any]:
    pool = build_candidate_pool(payloads)
    frames = build_observation_frames(pool, config)
    forward = _directional_support(frames, config, reverse=False)
    backward = _directional_support(frames, config, reverse=True)
    selected = _global_track(frames, forward, backward, config)
    timeline = _timeline(selected, frames, forward, backward, config)

    observed = [x for x in timeline if str(x.get("observation_type", "")).startswith("OBSERVED")]
    ambiguous = [x for x in timeline if x.get("observation_type") == "AMBIGUOUS"]
    interpolated = [x for x in timeline if x.get("observation_type") == "INTERPOLATED"]
    source_counts: dict[str, int] = {}
    for x in observed:
        for source in x.get("sources", []):
            source_counts[source] = source_counts.get(source, 0) + 1

    diagnostics = []
    for fi in sorted(frames):
        diagnostics.append({
            "frame_index": fi,
            "candidate_count_raw": len(pool.get(fi, [])),
            "candidate_count_clustered": len(frames[fi]),
            "candidates": [
                {
                    "observation_id": x.observation_id,
                    "center_x_px": round(x.center_x, 4),
                    "center_y_px": round(x.center_y, 4),
                    "short_side_px": round(x.short_side, 4) if x.short_side is not None else None,
                    "raw_confidence": round(x.raw_confidence, 6),
                    "detector_score": round(x.detector_score, 6),
                    "sources": list(x.sources),
                    "forward_support": round(forward.get(x.observation_id, 0.0), 6),
                    "backward_support": round(backward.get(x.observation_id, 0.0), 6),
                }
                for x in frames[fi]
            ],
        })

    return {
        "contract_version": CONTRACT_VERSION,
        "benchmark_id": next((p.get("benchmark_id") for p in payloads if p.get("benchmark_id")), None),
        "source_video_sha256": next((p.get("source_video_sha256") for p in payloads if p.get("source_video_sha256")), None),
        "method": {
            "name": "Temporal Identity Fusion V0.1",
            "causal": False,
            "uses_future_frames": True,
            "components": [
                "multi-eye spatial clustering",
                "motion continuity",
                "size continuity",
                "optional appearance continuity",
                "forward/backward support",
                "hard no-teleport kinematic edge gating",
                "strong-anchor-aware global dynamic-programming segment selection",
                "path-conditioned ambiguity scoring",
                "explicit retrospective interpolation provenance",
            ],
            "excluded_in_v0_1": ["human-ball scoring", "physics scoring", "local high-resolution re-detection", "learned fusion", "canonical-test-specific tuning"],
            "config": asdict(config),
        },
        "summary": {
            "input_eye_count": len(payloads),
            "frames_with_candidates": len(frames),
            "raw_candidate_count": sum(len(v) for v in pool.values()),
            "clustered_candidate_count": sum(len(v) for v in frames.values()),
            "strong_anchor_candidate_count": sum(
                _is_anchor(obs, config) for items in frames.values() for obs in items
            ),
            "selected_observed_frames": len(observed),
            "selected_ambiguous_frames": len(ambiguous),
            "selected_anchor_frames": sum(bool(x.get("is_strong_anchor")) for x in observed),
            "interpolated_frames": len(interpolated),
            "track_start_frame": timeline[0]["frame_index"] if timeline else None,
            "track_end_frame": timeline[-1]["frame_index"] if timeline else None,
            "source_frame_contributions": source_counts,
        },
        "track": timeline,
        "diagnostics": diagnostics,
    }
