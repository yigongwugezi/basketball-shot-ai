#!/usr/bin/env python3
"""Burned-set flight lifecycle ablation after event-conditioned TAPNext.

TAPNext is correspondence evidence only.  Once it reports not-visible, only
an existing detector candidate that agrees with the already observed flight
can reacquire identity.  Tracker-only geometry is never promoted to a ball.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    _candidate_local_score,
    _candidate_track_item,
)
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import full_pool

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = EXAM / "PREDICTIONS"
ANCHORS = EXAM / "V4_INTERACTION_ANCHOR" / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"
HOOPS = EXAM / "V5_HOOP_EVIDENCE.json"
V4 = "V4_EVENT_HAND_BALL_TAPNEXT"
V5 = "V5_VISIBILITY_AWARE_FLIGHT_LIFECYCLE"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _xy(item: dict) -> tuple[float, float]:
    return float(item["center_x_px"]), float(item["center_y_px"])


def _fit(points: list[tuple[int, float, float]], frame: int) -> tuple[float, float, float]:
    """Robust image-space constant-acceleration prediction and residual scale."""
    recent = points[-14:]
    t = np.asarray([row[0] for row in recent], dtype=float)
    x = np.asarray([row[1] for row in recent], dtype=float)
    y = np.asarray([row[2] for row in recent], dtype=float)
    origin = t[-1]
    u = t - origin
    # Horizontal image motion is close to linear over one shot.  Vertical
    # image motion needs curvature; fall back safely when support is short.
    x_degree = 1 if len(recent) >= 2 else 0
    y_degree = 2 if len(recent) >= 5 else (1 if len(recent) >= 2 else 0)
    x_coef = np.polyfit(u, x, x_degree)
    y_coef = np.polyfit(u, y, y_degree)
    target = float(frame) - origin
    px = float(np.polyval(x_coef, target))
    py = float(np.polyval(y_coef, target))
    residual = np.hypot(x - np.polyval(x_coef, u), y - np.polyval(y_coef, u))
    return px, py, float(np.median(residual)) if residual.size else 0.0


def _static_locus_hits(pools: dict, frame: int, candidate, lookback: int = 20, lag: int = 5) -> int:
    """Count detections that predate arrival at a locus, excluding recent path."""
    radius = max(0.75 * float(candidate.short_side or 1.0), 4.0)
    return sum(
        any(
            math.hypot(other.center_x - candidate.center_x, other.center_y - candidate.center_y) <= radius
            for other in pools.get(previous) or []
        )
        for previous in range(max(min(pools), frame - lookback), max(min(pools), frame - lag))
    )


def _near_rim(x: float, y: float, hoop_xyxy: list[float]) -> tuple[bool, float]:
    x1, y1, x2, y2 = map(float, hoop_xyxy)
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    near = abs(x - center_x) <= 1.5 * width and y1 - 2.5 * height <= y <= y2 + 1.5 * height
    return near, center_y


def _point_static_locus_hits(pools: dict, frame: int, x: float, y: float, diameter: float) -> int:
    radius = max(0.75 * diameter, 4.0)
    return sum(
        any(math.hypot(candidate.center_x - x, candidate.center_y - y) <= radius for candidate in pools.get(prior) or [])
        for prior in range(max(min(pools), frame - 20), max(min(pools), frame - 5))
    )


def _direct_tracker_agreement(item: dict) -> float | None:
    """Return TAPNext agreement only when it supported a direct candidate."""
    values = [
        float(evidence["agreement"])
        for evidence in item.get("evidence") or []
        if evidence.get("role") == "additive_candidate_correspondence" and evidence.get("agreement") is not None
    ]
    return max(values, default=None)


def _visibility_loss_seed(chosen: dict[int, dict], phase_start: int, first_lost: int) -> list[tuple[int, float, float]]:
    """Use recent direct history when correspondence blinks before release."""
    direct = [
        (frame, *_xy(item))
        for frame, item in sorted(chosen.items())
        if frame < first_lost and item.get("observation_type") != "AMBIGUOUS"
    ]
    if first_lost <= phase_start:
        return direct[-10:]
    return [row for row in direct if row[0] >= phase_start - 8]


def extend_after_visibility_loss(
    x1: dict,
    v4_identity: dict,
    pools: dict,
    event_frame: int,
    first_lost: int | None,
    hoop_xyxy: list[float] | None,
    wrist_track: dict[int, tuple[float, float]] | None = None,
    phase_start_frame: int | None = None,
):
    identity = copy.deepcopy(v4_identity)
    chosen = {int(item["frame_index"]): item for item in identity.get("track") or []}
    if not chosen:
        return identity, [], None
    phase_start = int(event_frame if phase_start_frame is None else min(event_frame, phase_start_frame))
    # Tracker visibility is not a flight-lifecycle terminal.  A tracker may
    # remain "visible" while drifting to the hand/background, and a directly
    # observed ball may reach the rim before any visibility loss is reported.
    effective_first_lost = first_lost if first_lost is not None else max(chosen) + 1

    rim_arrival = None
    drift_frame = None
    drift_reason = None
    drift_evidence = None
    if hoop_xyxy is not None:
        observed = [(frame, *_xy(item)) for frame, item in sorted(chosen.items()) if frame >= phase_start]
        for index in range(2, len(observed)):
            frame, x, y = observed[index]
            near_rim, center_y = _near_rim(x, y, hoop_xyxy)
            descending = y > observed[index - 2][2]
            if rim_arrival is None and descending and near_rim:
                rim_arrival = frame
            if rim_arrival is not None and (y >= center_y or frame - rim_arrival >= 5):
                chosen = {key: value for key, value in chosen.items() if key <= frame}
                identity["track"] = [chosen[key] for key in sorted(chosen)]
                detail = [{"frame": frame, "status": "RIM_INTERACTION_DIRECT_TERMINAL_BEFORE_TRACKER_LOSS"}]
                identity["recovery_v5_flight_lifecycle"] = {
                    "production_eligible": False,
                    "tracker_role": "additive correspondence before loss; never direct evidence",
                    "reacquisition_rule": "existing detector candidate plus observed-flight consistency",
                    "static_conflict_role": "negative evidence only",
                    "detail": detail,
                    "terminal_frame": frame,
                    "rim_arrival_frame": rim_arrival,
                }
                return identity, detail, frame

    observed_direct = [
        (frame, *_xy(item), float(item.get("apparent_short_side_px") or 1.0))
        for frame, item in sorted(chosen.items())
        if frame >= event_frame and item.get("observation_type") != "AMBIGUOUS"
    ]
    speeds = [
        math.hypot(observed_direct[index][1] - observed_direct[index - 1][1], observed_direct[index][2] - observed_direct[index - 1][2])
        / max((observed_direct[index][3] + observed_direct[index - 1][3]) / 2.0, 1.0)
        for index in range(1, len(observed_direct))
    ]
    for index in range(1, len(observed_direct)):
        frame, x, y, diameter = observed_direct[index]
        prior = observed_direct[index - 1]
        elapsed = max(frame - prior[0], 1)
        normalized_speed = math.hypot(x - prior[1], y - prior[2]) / max((diameter + prior[3]) / 2.0, 1.0) / elapsed
        near_rim = False if hoop_xyxy is None else _near_rim(x, y, hoop_xyxy)[0]
        # A real release can create an abrupt speed increase.  Speed is drift
        # evidence only when the direct detector observation also conflicts
        # with correspondence; detector+tracker agreement must not be vetoed
        # merely because the ball has just accelerated away from the hand.
        tracker_agreement = _direct_tracker_agreement(chosen[frame])
        correspondence_conflict = tracker_agreement is None or tracker_agreement < 0.45
        if index >= 5 and normalized_speed > 4.0 and correspondence_conflict and not near_rim:
            drift_frame = prior[0] + 1
            drift_reason = "unsupported_high_speed_discontinuity"
            drift_evidence = {"trigger_frame": frame, "normalized_speed": round(normalized_speed, 4),
                              "tracker_agreement": tracker_agreement}
            break
    for index in range(5, len(observed_direct)):
        if drift_frame is not None:
            break
        frame, x, y, diameter = observed_direct[index]
        prior_speed = float(np.median(speeds[max(0, index - 5):index - 2]))
        recent_speed = float(np.median(speeds[index - 2:index + 1]))
        static_support = _point_static_locus_hits(pools, frame, x, y, diameter)
        near_rim = False if hoop_xyxy is None else _near_rim(x, y, hoop_xyxy)[0]
        flight_displacement = math.hypot(x - observed_direct[0][1], y - observed_direct[0][2]) / max(diameter, 1.0)
        wrist = (wrist_track or {}).get(frame)
        still_hand_controlled = wrist is not None and math.hypot(x - wrist[0], y - wrist[1]) / max(diameter, 1.0) <= 2.0
        # A true ball necessarily departs from a locus that was occupied during
        # hand control.  Persistence becomes a background conflict only when
        # the selected point has also slowed at that locus; a fast departure
        # is launch evidence, not a static-object arrival.
        entered_background_locus = (static_support >= 8 and flight_displacement > 2.0 and recent_speed < 0.45
                                    and not near_rim)
        stalled_in_background_locus = (prior_speed > 0.5 and recent_speed < 0.3 and static_support >= 5
                                       and not near_rim)
        if entered_background_locus or stalled_in_background_locus:
            drift_frame = observed_direct[index - 2][0]
            drift_reason = "entered_background_locus" if entered_background_locus else "stalled_in_background_locus"
            drift_evidence = {
                "trigger_frame": frame,
                "prior_speed": round(prior_speed, 4),
                "recent_speed": round(recent_speed, 4),
                "static_support": static_support,
                "flight_displacement": round(flight_displacement, 4),
                "still_hand_controlled": still_hand_controlled,
            }
            break
    if drift_frame is not None and drift_frame < effective_first_lost:
        survival = StateAwareFusionConfig()
        branch = None
        for frame in range(max(phase_start - 6, min(pools)), drift_frame + 1):
            selected = chosen.get(frame)
            previous = chosen.get(frame - 1)
            if selected is None or previous is None:
                continue
            selected_x, selected_y = _xy(selected)
            previous_x, previous_y = _xy(previous)
            for candidate in pools.get(frame) or []:
                if candidate.raw_confidence < survival.override_anchor_raw_confidence or len(candidate.sources) < survival.override_anchor_min_sources:
                    continue
                separation = math.hypot(candidate.center_x - selected_x, candidate.center_y - selected_y) / max(candidate.short_side, 1.0)
                elapsed_speed = math.hypot(candidate.center_x - previous_x, candidate.center_y - previous_y) / max(candidate.short_side, 1.0)
                if separation >= 1.5 and elapsed_speed <= survival.max_speed_short_sides_per_second / 30.0:
                    branch = (frame, candidate)
                    break
            if branch is not None:
                break
        if branch is not None:
            branch_frame, candidate = branch
            chosen = {frame: item for frame, item in chosen.items() if frame < branch_frame}
            item = _candidate_track_item(candidate)
            item["evidence"].append({
                "source": "visibility_aware_flight_lifecycle",
                "role": "direct_competitive_reanchor_after_tracker_drift",
                "tracker_point_used_as_identity": False,
            })
            chosen[branch_frame] = item
            drift_frame = branch_frame
            effective_first_lost = branch_frame + 1
        else:
            effective_first_lost = drift_frame
            chosen = {frame: item for frame, item in chosen.items() if frame < drift_frame}

    seed = _visibility_loss_seed(chosen, phase_start, effective_first_lost)
    if len(seed) < 5:
        return identity, [{"frame": effective_first_lost, "status": "WITHHELD_INSUFFICIENT_FLIGHT_SEED"}], effective_first_lost

    config = PreReleaseRescueConfig()
    points = seed
    sizes = [float(chosen[frame].get("apparent_short_side_px") or 1.0) for frame, *_ in seed]
    gap = 0
    detail = []
    terminal = None
    last_xy = points[-1][1:]
    for frame in range(effective_first_lost, max(pools) + 1):
        px, py, fit_residual = _fit(points, frame)
        diameter = max(float(np.median(sizes[-10:])), 1.0)
        radius = max(2.5 * diameter, 12.0 + 3.0 * gap, 3.0 * fit_residual)
        previous_speed = math.hypot(points[-1][1] - points[-2][1], points[-1][2] - points[-2][2])
        options = []
        for candidate in pools.get(frame) or []:
            distance = math.hypot(candidate.center_x - px, candidate.center_y - py)
            if distance > radius:
                continue
            evidence, multi = _candidate_local_score(candidate, config)
            actual_step = math.hypot(candidate.center_x - last_xy[0], candidate.center_y - last_xy[1])
            # A background ball cannot replace a moving flight simply because
            # it is a real basketball and happens to be persistent.
            static_conflict = previous_speed > 0.45 * diameter and actual_step < 0.18 * diameter
            static_hits = _static_locus_hits(pools, frame, candidate)
            # This branch is strictly post-release/lost-tracker.  A locus that
            # already contained a ball-like detection through half the recent
            # window is background evidence, not flight reacquisition.
            persistent_static_locus = static_hits >= 6
            if static_conflict or persistent_static_locus:
                continue
            agreement = math.exp(-distance / max(radius, 1.0))
            score = 0.62 * agreement + 0.28 * evidence + 0.10 * multi
            options.append((score, -distance, candidate, agreement))

        if not options:
            gap += 1
            detail.append({
                "frame": frame,
                "status": "AMBIGUOUS_PREDICTION_ONLY",
                "predicted_xy": [round(px, 3), round(py, 3)],
                "gate_radius_px": round(radius, 3),
            })
            if rim_arrival is not None:
                terminal = frame
                detail[-1]["status"] = "RIM_INTERACTION_OCCLUDED_TERMINAL"
                break
            if gap > 5:
                terminal = frame
                detail[-1]["status"] = "OUT_OF_VIEW_OR_UNSUPPORTED_TERMINAL"
                break
            continue

        score, negative_distance, candidate, agreement = max(options, key=lambda row: row[:2])
        item = _candidate_track_item(candidate)
        item["evidence"].append({
            "source": "visibility_aware_flight_lifecycle",
            "role": "direct_candidate_ballistic_reacquisition",
            "agreement": round(agreement, 6),
            "tracker_point_used_as_identity": False,
        })
        chosen[frame] = item
        points.append((frame, float(candidate.center_x), float(candidate.center_y)))
        sizes.append(float(candidate.short_side or diameter))
        last_xy = (float(candidate.center_x), float(candidate.center_y))
        detail.append({
            "frame": frame,
            "status": "DIRECT_BALLISTIC_REACQUISITION" if gap else "DIRECT_BALLISTIC_CONTINUATION",
            "candidate_id": candidate.observation_id,
            "distance_to_prediction_px": round(-negative_distance, 3),
            "gate_radius_px": round(radius, 3),
            "agreement": round(agreement, 6),
            "prior_gap_frames": gap,
            "static_locus_lookback_hits": _static_locus_hits(pools, frame, candidate),
        })
        gap = 0

        if hoop_xyxy is not None:
            x1h, y1h, x2h, y2h = map(float, hoop_xyxy)
            width = max(x2h - x1h, 1.0)
            height = max(y2h - y1h, 1.0)
            center_x = (x1h + x2h) / 2.0
            center_y = (y1h + y2h) / 2.0
            descending = len(points) >= 3 and points[-1][2] > points[-3][2]
            near_rim = (
                abs(float(candidate.center_x) - center_x) <= 1.5 * width
                and y1h - 2.5 * height <= float(candidate.center_y) <= y2h + 1.5 * height
            )
            if rim_arrival is None and descending and near_rim:
                rim_arrival = frame
                detail[-1]["rim_state"] = "RIM_APPROACH_CONFIRMED"
            crossed_rim_plane = rim_arrival is not None and float(candidate.center_y) >= center_y
            arrival_timeout = rim_arrival is not None and frame - rim_arrival >= 5
            if crossed_rim_plane or arrival_timeout:
                terminal = frame
                detail[-1]["status"] = "RIM_INTERACTION_DIRECT_TERMINAL"
                break

    identity["track"] = [chosen[frame] for frame in sorted(chosen)]
    identity["recovery_v5_flight_lifecycle"] = {
        "production_eligible": False,
        "tracker_role": "additive correspondence before loss; never direct evidence",
        "reacquisition_rule": "existing detector candidate plus observed-flight consistency",
        "static_conflict_role": "negative evidence only",
        "detail": detail,
        "terminal_frame": terminal,
        "rim_arrival_frame": rim_arrival,
        "tracker_drift_veto_frame": drift_frame,
        "tracker_drift_veto_reason": drift_reason,
        "tracker_drift_veto_evidence": drift_evidence,
        "phase_start_frame": phase_start,
    }
    return identity, detail, terminal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", type=int)
    args = parser.parse_args()
    anchors = {int(row["case"]): row for row in load(ANCHORS)["cases"]}
    hoops = {int(row["case"]): row for row in load(HOOPS)["cases"]}
    cases = args.cases or sorted(
        case for case, row in anchors.items()
        if row.get("anchor")
        and (PRED / f"CASE_{case:02d}" / V4 / "IDENTITY.json").is_file()
    )
    summary = []
    for case in cases:
        base = PRED / f"CASE_{case:02d}" / "A2_BASELINE"
        v4 = PRED / f"CASE_{case:02d}" / V4
        out = PRED / f"CASE_{case:02d}" / V5
        x1 = load(base / "FIRST_PASS_X1.json")
        v4_identity = load(v4 / "IDENTITY.json")
        v4_result = load(v4 / "RESULT.json")
        event = int(anchors[case]["evidence"]["event_frame"])
        identity, detail, terminal = extend_after_visibility_loss(
            x1,
            v4_identity,
            full_pool(x1),
            event,
            v4_result.get("first_tracker_not_visible"),
            hoops.get(case, {}).get("hoop_xyxy"),
        )
        added = [row for row in detail if row["status"].startswith("DIRECT_")]
        result = {
            "schema_version": "P_EYE_FRESH_V5_FLIGHT_LIFECYCLE_V1",
            "case": case,
            "event_frame": event,
            "first_tracker_not_visible": v4_result.get("first_tracker_not_visible"),
            "direct_reacquisition_frames": [row["frame"] for row in added],
            "direct_reacquisition_count": len(added),
            "terminal_frame": terminal,
            "rim_arrival_frame": (identity.get("recovery_v5_flight_lifecycle") or {}).get("rim_arrival_frame"),
            "tracker_drift_veto_frame": (identity.get("recovery_v5_flight_lifecycle") or {}).get("tracker_drift_veto_frame"),
            "last_direct_identity_frame": max((int(item["frame_index"]) for item in identity.get("track") or []), default=None),
            "ground_truth_read": False,
            "detail": detail,
        }
        save(out / "IDENTITY.json", identity)
        save(out / "RESULT.json", result)
        summary.append(result)
        print(
            f"CASE {case:02d}: lost={result['first_tracker_not_visible']} "
            f"reacquired={result['direct_reacquisition_count']} "
            f"last={result['last_direct_identity_frame']} terminal={terminal}",
            flush=True,
        )
    save(EXAM / "V5_FLIGHT_LIFECYCLE_SUMMARY.json", {"cases": summary, "ground_truth_read": False})


if __name__ == "__main__":
    main()
