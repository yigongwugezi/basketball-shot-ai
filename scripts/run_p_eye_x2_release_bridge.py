from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_release_bridge import (
    CONTRACT_VERSION,
    build_human_ball_release_from_fused_track,
    fusion_track_to_human_ball_points,
    release_epoch_from_human_ball,
    select_trusted_flight_candidate,
)
from benchmarks.reference_v1.model_adapters import RtmlibPoseAdapter
from reference_v1.analysis import (
    _mean_available,
    _normalize,
    _smooth,
    build_signals,
)
from reference_v1.perception import _iou, select_ball_supported_pose_track
from reference_v1.pipeline import (
    POSE_MODEL_PATH,
    infer_video,
    read_video_metadata,
)
from reference_v1.pose.reliability import build_analysis_pose


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_shooting_side(
    signals: list[dict[str, Any]],
    fusion_payload: dict[str, Any],
    fallback: str,
) -> str:
    points = {
        int(point["frame"]): point
        for point in fusion_track_to_human_ball_points(fusion_payload)
    }
    supported: dict[str, bool] = {}
    for side in ("left", "right"):
        run = 0
        supported[side] = False
        for signal in signals:
            frame = int(signal["frame_index"])
            point = points.get(frame)
            wrist = signal.get(f"{side}_release_wrist_point")
            direct_contact = (
                wrist is not None
                and point is not None
                and point.get("ball_status") == "DETECTED"
                and float(point.get("confidence") or 0.0) >= 0.2
                and point.get("center") is not None
                and float(point.get("diameter") or 0.0) > 0.0
                and math.dist(wrist, point["center"]) / float(point["diameter"]) <= 1.75
            )
            run = run + 1 if direct_contact else 0
            if run >= 3:
                supported[side] = True
                break
    opposite = "right" if fallback == "left" else "left"
    return fallback if supported[fallback] or not supported[opposite] else opposite


def release_event_local_evidence(
    signals: list[dict[str, Any]],
    fusion_payload: dict[str, Any],
    shooting_side: str,
    pose_only_index: int,
) -> dict[str, Any]:
    """Qualify only the local target-arm and direct-ball evidence needed for release."""
    pose_frame = int(signals[pose_only_index]["frame_index"])
    start, end = pose_frame - 18, pose_frame + 20
    points = {
        int(point["frame"]): point
        for point in fusion_track_to_human_ball_points(
            fusion_payload,
            start_frame=start,
            end_frame=end,
        )
    }
    runs: list[list[tuple[int, float]]] = []
    current: list[tuple[int, float]] = []
    previous_frame: int | None = None
    previous_wrist: list[float] | None = None
    previous_scale: float | None = None
    for signal in signals:
        frame = int(signal["frame_index"])
        if frame < start or frame > end:
            continue
        point = points.get(frame)
        wrist = signal.get(f"{shooting_side}_release_wrist_point")
        scale = signal.get(f"{shooting_side}_release_arm_scale_px")
        valid = (
            not signal.get("ambiguous_shooter")
            and wrist is not None
            and scale is not None
            and math.isfinite(float(scale))
            and float(scale) > 1.0
            and point is not None
            and point.get("ball_status") == "DETECTED"
            and float(point.get("confidence") or 0.0) >= 0.2
            and point.get("center") is not None
            and float(point.get("diameter") or 0.0) > 0.0
        )
        if not valid:
            if current:
                runs.append(current)
            current = []
            previous_frame = previous_wrist = previous_scale = None
            continue
        distance = math.dist(wrist, point["center"]) / float(point["diameter"])
        if previous_frame is not None:
            wrist_jump = math.dist(wrist, previous_wrist) / max(
                float(scale),
                float(previous_scale),
                1.0,
            )
            if frame != previous_frame + 1 or wrist_jump > 1.0:
                runs.append(current)
                current = []
        current.append((frame, distance))
        previous_frame, previous_wrist, previous_scale = frame, wrist, float(scale)
    if current:
        runs.append(current)

    eligible = [run for run in runs if len(run) >= 3 and min(value for _, value in run) <= 1.75]
    best = max(eligible, key=len) if eligible else []
    return {
        "status": "AVAILABLE" if best else "INSUFFICIENT_DATA",
        "reason": (
            "local_target_arm_and_direct_ball_evidence_sufficient"
            if best
            else "no_continuous_local_target_arm_and_direct_ball_contact_evidence"
        ),
        "window_frames": [start, end],
        "maximum_consecutive_evidence_frames": max((len(run) for run in runs), default=0),
        "qualified_consecutive_evidence_frames": len(best),
        "minimum_wrist_ball_distance_diameters": (
            round(min(value for _, value in best), 4) if best else None
        ),
        "qualified_frame_range": [best[0][0], best[-1][0]] if best else [None, None],
    }


def release_pose_candidates(
    signals: list[dict[str, Any]],
    fusion_payload: dict[str, Any],
    fps: float,
    preferred_side: str,
    *,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Enumerate a bounded set of separated pose peaks with direct local ball support."""
    if len(signals) < 3:
        return []
    count = len(signals)
    start = max(0, round(count * 0.15))
    stop = max(start + 1, min(count, round(count * 0.9)))
    minimum_peak_gap = max(6, round(0.2 * fps))
    candidates: list[dict[str, Any]] = []
    for side in (preferred_side, "right" if preferred_side == "left" else "left"):
        elbow_raw = np.asarray(
            [signal[f"{side}_release_arm_angle"] for signal in signals], dtype=float
        )
        wrist_raw = np.asarray(
            [signal[f"{side}_release_wrist_height"] for signal in signals], dtype=float
        )
        if np.sum(np.isfinite(elbow_raw) & np.isfinite(wrist_raw)) < 3:
            continue
        wrist = _smooth(wrist_raw)
        score = (
            0.40 * _normalize(wrist)
            + 0.30 * _normalize(_smooth(elbow_raw))
            + 0.30 * _normalize(np.gradient(wrist) * fps)
        )
        peaks = sorted(
            range(start, stop),
            key=lambda index: float(score[index]),
            reverse=True,
        )
        separated: list[int] = []
        for index in peaks:
            if any(abs(index - kept) < minimum_peak_gap for kept in separated):
                continue
            separated.append(index)
            evidence = release_event_local_evidence(
                signals, fusion_payload, side, index
            )
            if evidence["status"] == "AVAILABLE":
                candidates.append({
                    "frame_index": int(signals[index]["frame_index"]),
                    "signal_index": index,
                    "shooting_side": side,
                    "pose_score": round(float(score[index]), 6),
                    "local_evidence": evidence,
                    "release_score": score,
                })

    ranked = sorted(
        candidates,
        key=lambda item: (
            item["pose_score"],
            item["shooting_side"] == preferred_side,
        ),
        reverse=True,
    )
    distinct: list[dict[str, Any]] = []
    for candidate in ranked:
        start_frame, end_frame = candidate["local_evidence"]["qualified_frame_range"]
        if any(
            start_frame <= kept["local_evidence"]["qualified_frame_range"][1]
            and end_frame >= kept["local_evidence"]["qualified_frame_range"][0]
            for kept in distinct
        ):
            continue
        distinct.append(candidate)
        if len(distinct) == limit:
            break
    return distinct


def merge_product_pose_context(rows: list[dict], product_frames: list[dict]) -> tuple[list[dict], int]:
    """Use a qualified product identity only where research pose is absent or follows another person."""
    indexed = {item['frame_index']: item.get('pose') for item in product_frames}
    merged, replaced = [], 0
    for row in rows:
        pose = indexed.get(row['frame_index']) or {}
        points = pose.get('keypoints') or []
        box = pose.get('bbox_xyxy')
        original = row.get('raw_pose') or row.get('pose') or {}
        original_scores = original.get('confidence') or []
        original_box = original.get('bbox')
        qualified = (len(points) == 17 and isinstance(points[0], dict) and box and len(box) == 4
                     and pose.get('shooter_track_id') is not None
                     and float(pose.get('shooter_selection_confidence') or 0) >= .8
                     and not pose.get('identity_break') and not pose.get('identity_ambiguous')
                     and sum(float(point.get('confidence') or 0) >= .5 for point in points) >= 12
                     and all(math.isfinite(float(point.get(axis, float('nan'))))
                             for point in points for axis in ('x', 'y')))
        wrong_person = original_box and box and _iou(original_box, box) < .2
        if qualified and (sum(float(score) >= .25 for score in original_scores) < 7 or wrong_person):
            replacement = {
                'bbox': list(box),
                'keypoints': [[point['x'], point['y']] for point in points],
                'confidence': [point.get('confidence', 0) for point in points],
                'person_count': int(pose.get('competing_person_count') or 1),
                'shooter_track_id': pose['shooter_track_id'],
                'shooter_selection_confidence': pose['shooter_selection_confidence'],
                'identity_break': False, 'identity_ambiguous': False,
                'selection': 'qualified_product_pose_context',
                'provenance': ['yolo11n_pose_product_temporal_shooter_context'],
            }
            row = {**row, 'pose': replacement, 'raw_pose': replacement}
            replaced += 1
        merged.append(row)
    return merged, replaced


def build_pose_context(
    source_video: Path,
    fusion_payload: dict[str, Any],
    shooter_focus_by_frame: dict[int, tuple[float, float]] | None = None,
    product_frames: list[dict] | None = None,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    str,
    int | None,
    np.ndarray,
    dict[str, Any],
]:
    metadata = read_video_metadata(source_video)
    if not POSE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Reference V1 pose detector missing: {POSE_MODEL_PATH}")

    started = time.perf_counter()
    person_model = YOLO(str(POSE_MODEL_PATH))
    pose_model = RtmlibPoseAdapter("rtmpose")
    rows, inference_runtime = infer_video(
        source_video,
        person_model,
        pose_model,
        None,  # P-EYE supplies ball identity; do not run legacy V1 ball detector.
        metadata,
        pose_backbone="rtmpose",
        shooter_focus_by_frame=shooter_focus_by_frame,
        retain_person_candidates=True,
    )
    candidates_by_frame = {
        int(row["frame_index"]): row.get("person_candidates") or [] for row in rows
    }
    ball_by_frame = {
        int(item["frame_index"]): (
            float(item["center_x_px"]),
            float(item["center_y_px"]),
            float(item.get("apparent_short_side_px") or 0.0),
        )
        for item in fusion_payload.get("track") or []
        if str(item.get("observation_type") or "").startswith("OBSERVED")
        and item.get("center_x_px") is not None
        and item.get("center_y_px") is not None
        and float(item.get("apparent_short_side_px") or 0.0) > 0.0
    }
    has_multiple_people = any(len(candidates) > 1 for candidates in candidates_by_frame.values())
    if has_multiple_people:
        selected_track, shooter_identity = select_ball_supported_pose_track(
            candidates_by_frame,
            ball_by_frame,
        )
        selected_candidates = {
            frame: [candidate] for frame, candidate in selected_track.items()
        }
        selected_rows, selected_runtime = infer_video(
            source_video,
            person_model,
            RtmlibPoseAdapter("rtmpose"),
            None,
            metadata,
            pose_backbone="rtmpose",
            shooter_focus_by_frame=shooter_focus_by_frame,
            person_candidates_by_frame=selected_candidates,
            shooter_selection_source=(
                "stable_multiframe_x1_ball_hand_pose_track"
                if selected_track
                else "withheld_no_stable_multiframe_ball_hand_pose_track"
            ),
        )
        rows = selected_rows
        inference_runtime = {
            key: float(inference_runtime.get(key) or 0.0)
            + float(selected_runtime.get(key) or 0.0)
            for key in set(inference_runtime) | set(selected_runtime)
        }
    else:
        selected_track = {}
        person_present = any(candidates_by_frame.values())
        shooter_identity = {
            "status": "AVAILABLE" if person_present else "WITHHELD",
            "reason": "single_person_continuity" if person_present else "no_pose_person_candidates",
            "candidate_track_count": 1 if person_present else 0,
            "support_frame_count": 0,
        }
    if not rows:
        raise RuntimeError("RTMPose stage produced no rows.")

    rows, product_replacements = merge_product_pose_context(rows, product_frames or [])
    rows = build_analysis_pose(rows, smooth=False)
    signals, shooting_side = build_signals(
        rows,
        int(metadata["width"]),
        int(metadata["height"]),
        pose_key="analysis_pose",
    )
    shooting_side = release_shooting_side(signals, fusion_payload, shooting_side)

    pose_coverage = (
        float(np.mean([signal["pose_found"] for signal in signals]))
        if signals
        else 0.0
    )
    elbow_raw = np.asarray(
        [signal[f"{shooting_side}_release_arm_angle"] for signal in signals],
        dtype=float,
    )
    wrist_raw = np.asarray(
        [signal[f"{shooting_side}_release_wrist_height"] for signal in signals],
        dtype=float,
    )
    knee_raw = np.asarray(
        [
            _mean_available(signal["left_knee"], signal["right_knee"])
            for signal in signals
        ],
        dtype=float,
    )
    hip_raw = np.asarray(
        [signal["hip_y"] for signal in signals],
        dtype=float,
    )
    signal_coverage = (
        float(
            np.mean(
                np.isfinite(elbow_raw)
                & np.isfinite(wrist_raw)
                & np.isfinite(knee_raw)
                & np.isfinite(hip_raw)
            )
        )
        if signals
        else 0.0
    )
    release_arm_coverage = (
        float(np.mean(np.isfinite(elbow_raw) & np.isfinite(wrist_raw)))
        if signals
        else 0.0
    )

    pose_info = {
        "backbone": "RTMPose-m Body7 256x192 + qualified YOLO11n-pose context" if product_replacements else "RTMPose-m Body7 256x192",
        "person_detector": "yolo11n-pose temporal shooter continuity",
        "shooting_side": shooting_side,
        "pose_coverage": pose_coverage,
        "signal_coverage": signal_coverage,
        "release_arm_coverage": release_arm_coverage,
        "runtime_seconds": time.perf_counter() - started,
        "runtime_breakdown_ms": inference_runtime,
        "legacy_ball_detector_ran": False,
        "shooter_identity": shooter_identity,
        "product_pose_context_replaced_frames": product_replacements,
    }
    if len(signals) < 10 or np.sum(np.isfinite(elbow_raw) & np.isfinite(wrist_raw)) < 3:
        pose_info.update(
            status="INSUFFICIENT_DATA",
            pose_only_release_frame=None,
            reason=(
                "Local target-arm evidence is insufficient for Human-Ball release: "
                f"frames={len(signals)}, release_arm_coverage={release_arm_coverage:.3f}"
            ),
        )
        return metadata, rows, signals, shooting_side, None, np.asarray([]), pose_info

    candidates = release_pose_candidates(
        signals,
        fusion_payload,
        float(metadata["fps"]),
        shooting_side,
    )
    pose_info["release_candidates"] = [
        {key: value for key, value in candidate.items() if key != "release_score"}
        for candidate in candidates
    ]
    elbow = _smooth(elbow_raw)
    wrist = _smooth(wrist_raw)
    release_score = (
        0.40 * _normalize(wrist)
        + 0.30 * _normalize(elbow)
        + 0.30 * _normalize(np.gradient(wrist) * float(metadata["fps"]))
    )
    count = len(signals)
    start = max(0, round(count * 0.15))
    stop = max(start + 1, min(count, round(count * 0.9)))
    pose_only_index = start + int(np.argmax(release_score[start:stop]))
    local_evidence = release_event_local_evidence(
        signals,
        fusion_payload,
        shooting_side,
        pose_only_index,
    )
    if local_evidence["status"] != "AVAILABLE":
        pose_info.update(
            status="INSUFFICIENT_DATA",
            pose_only_release_frame=None,
            reason=str(local_evidence["reason"]),
            release_event_local_evidence=local_evidence,
        )
        return metadata, rows, signals, shooting_side, None, np.asarray([]), pose_info

    pose_info.update(
        status="AVAILABLE",
        pose_only_release_frame=int(signals[pose_only_index]["frame_index"]),
        release_event_local_evidence=local_evidence,
    )
    return (
        metadata,
        rows,
        signals,
        shooting_side,
        pose_only_index,
        release_score,
        pose_info,
    )


def withheld_human_ball_release(fps: float, reason: str) -> dict[str, Any]:
    return {
        "schema_version": "human_ball_release_v1+p_eye_x1_bridge_v0_2",
        "release_search": {"strategy": "WITHHELD_INSUFFICIENT_POSE", "selected_side": None},
        "ball_track_status": "ok",
        "contact_state_coverage": 0.0,
        "contact_state_sequence": [],
        "release_pose": {"frame": None, "pose_only_frame": None, "status": "insufficient_data"},
        "strict_release": {"frame": None, "status": "insufficient_data", "reason": reason},
        "supporting_evidence": {"last_likely_contact_frame": None},
        "uncertainty": ["pose_evidence_insufficient"],
        "fps": fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run P-EYE X2.2 adaptive Human-Ball release search, interval ReleaseEpoch, "
            "and early TrustedFlight temporal support."
        )
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--fusion", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    benchmark = args.benchmark.resolve()
    manifest_path = benchmark / "canonical_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical manifest missing: {manifest_path}")
    manifest = load_json(manifest_path)

    fusion_path = (
        args.fusion.resolve()
        if args.fusion
        else (
            benchmark
            / "predictions"
            / "p_eye_x1_temporal_identity_fusion_v0_1.json"
        )
    )
    if not fusion_path.is_file():
        raise FileNotFoundError(f"P-EYE V0.1 fusion missing: {fusion_path}")
    fusion = load_json(fusion_path)

    source_video = Path(manifest["source_video"])
    if not source_video.is_file():
        raise FileNotFoundError(f"Source video missing: {source_video}")

    benchmark_id = str(manifest["benchmark_id"])
    if fusion.get("benchmark_id") != benchmark_id:
        raise RuntimeError(
            f"Benchmark mismatch: manifest={benchmark_id}, "
            f"fusion={fusion.get('benchmark_id')}"
        )

    expected_hash = str(manifest.get("source_video_sha256") or "")
    actual_hash = sha256(source_video)
    fusion_hash = str(fusion.get("source_video_sha256") or "")
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError("Source-video SHA256 no longer matches canonical manifest.")
    if fusion_hash and actual_hash != fusion_hash:
        raise RuntimeError("Fusion payload belongs to a different source video.")

    product_context_path = os.getenv('P_EYE_PRODUCT_POSE_CONTEXT', '').strip()
    product_context = load_json(Path(product_context_path)) if product_context_path else {}
    if product_context and product_context.get('source_video_sha256') != actual_hash:
        raise RuntimeError('Product pose context belongs to a different source video.')

    (
        metadata,
        rows,
        signals,
        shooting_side,
        pose_only_index,
        release_score,
        pose_info,
    ) = build_pose_context(
        source_video,
        fusion,
        {
            int(item["frame_index"]): (
                float(item["center_x_px"]),
                float(item["center_y_px"]),
            )
            for item in fusion.get("track") or []
            if str(item.get("observation_type") or "").startswith("OBSERVED")
            and item.get("center_x_px") is not None
            and item.get("center_y_px") is not None
        },
        product_frames=product_context.get('frames'),
    )

    if pose_only_index is None:
        human_ball = withheld_human_ball_release(float(metadata["fps"]), str(pose_info["reason"]))
    else:
        human_ball = build_human_ball_release_from_fused_track(
            rows,
            signals,
            shooting_side,
            "analysis_pose",
            pose_only_index,
            release_score,
            float(metadata["fps"]),
            fusion,
        )
        selected_side = ((human_ball.get("release_search") or {}).get("selected_side") or shooting_side)
        selected_pose_only = ((human_ball.get("release_pose") or {}).get("pose_only_frame"))
        pose_info["pose_preferred_shooting_side"] = shooting_side
        pose_info["pose_preferred_release_frame"] = pose_info["pose_only_release_frame"]
        pose_info["shooting_side"] = selected_side
        if selected_pose_only is not None:
            pose_info["pose_only_release_frame"] = int(selected_pose_only)
        pose_info["shooting_side_selection_source"] = "human_ball_preferred_arm_rescue_v0_2"
    release_epoch = release_epoch_from_human_ball(human_ball, fusion)
    strict_frame = (human_ball.get("strict_release") or {}).get("frame")
    trusted_flight = select_trusted_flight_candidate(
        fusion,
        strict_frame,
    )

    output = {
        "contract_version": CONTRACT_VERSION,
        "benchmark_id": benchmark_id,
        "source_video": str(source_video),
        "source_video_sha256": actual_hash,
        "method": {
            "name": "P-EYE X2.2 Adaptive Human-Ball / ReleaseEpoch / TrustedFlight Bridge",
            "ball_identity_source": "Temporal Identity Fusion V0.1",
            "pose_source": "Reference V1 RTMPose mainline",
            "contact_decoder": "Human-Ball V1 persistent-separation decoder",
            "causal": False,
            "uses_future_frames": True,
            "metric_geometry_refinement_included": False,
            "speed_and_angle_output_policy": "WITHHELD_PENDING_GEOMETRY_REFINEMENT",
            "frozen_inputs": {
                "p_eye_x1_parameters_changed": False,
                "human_ball_v1_thresholds_changed": False,
                "canonical_specific_tuning": False,
                "pose_window_is_hard_gate": False,
                "progressive_search_expansion": True,
                "two_arm_arbitration": True,
                "opposite_arm_is_rescue_only": True,
            },
        },
        "pose": pose_info,
        "human_ball_release": human_ball,
        "release_epoch": release_epoch,
        "trusted_flight": trusted_flight,
        "release_state": {
            "status": "WITHHELD_PENDING_GEOMETRY_REFINEMENT",
            "speed_mps": None,
            "elevation_angle_deg": None,
            "reason": (
                "P-EYE V0.1 qualifies basketball identity/temporal support, "
                "but fused detector bbox size is not yet a calibrated or "
                "refined basketball-diameter measurement."
            ),
            "next_required_stage": (
                "tracking-center/geometry separation plus robust basketball "
                "diameter refinement on TrustedFlight."
            ),
        },
        "summary": {
            "pose_only_release_frame": pose_info["pose_only_release_frame"],
            "human_ball_pose_release_frame": (
                human_ball.get("release_pose") or {}
            ).get("frame"),
            "last_likely_contact_frame": (
                human_ball.get("supporting_evidence") or {}
            ).get("last_likely_contact_frame"),
            "strict_release_frame": strict_frame,
            "strict_release_status": (
                human_ball.get("strict_release") or {}
            ).get("status"),
            "release_epoch_status": release_epoch.get("status"),
            "release_epoch_frames": [
                release_epoch.get("lower_frame"),
                release_epoch.get("upper_frame"),
            ],
            "trusted_flight_status": trusted_flight.get("status"),
            "trusted_flight_frames": [
                trusted_flight.get("start_frame"),
                trusted_flight.get("end_frame"),
            ],
            "trusted_flight_point_count": trusted_flight.get("point_count"),
            "trusted_flight_temporal_span_ms": trusted_flight.get(
                "temporal_span_ms"
            ),
            "metric_values_withheld": True,
        },
    }

    output_path = (
        args.output.resolve()
        if args.output
        else (
            benchmark
            / "predictions"
            / "p_eye_x2_human_ball_release_trusted_flight_v0_1.json"
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pose_sidecar = os.getenv("P_EYE_POSE_SIDECAR", "").strip()
    if pose_sidecar:
        display_rows = build_analysis_pose(rows, smooth=True)
        pose_payload = {
            "schema_version": "P_EYE_PRODUCT_POSE_V1",
            "source_video_sha256": actual_hash,
            "pose_model": pose_info["backbone"],
            "release_candidates": pose_info.get("release_candidates") or [],
            "frames": [
                {
                    "frame_index": int(row["frame_index"]),
                    "pose": row.get("analysis_pose"),
                }
                for row in display_rows
            ],
        }
        pose_path = Path(pose_sidecar).resolve()
        pose_path.parent.mkdir(parents=True, exist_ok=True)
        pose_path.write_text(
            json.dumps(pose_payload, ensure_ascii=False),
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "path": str(output_path),
                **output["summary"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
