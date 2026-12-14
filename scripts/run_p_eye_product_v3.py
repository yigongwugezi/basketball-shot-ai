#!/usr/bin/env python3
"""Run the frozen Recovery V3 eye on one product upload."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    _candidate_track_item,
    build_candidates,
    frozen_release_for_identity,
    wrist_track_from_x2,
)
from backend.p_eye_release_bridge import PROVISIONAL_MINIMUM_SUPPORT_SECONDS, _decode_release_attempt
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v2_tapnext_ablation import automatic_anchor
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import MATCH_RADIUS_DIAMETERS, build_identity

TAP_SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
METHOD = "P_EYE_PRODUCT_FULL_LIFECYCLE_V3"
DIRECT_MULTI_EYE = "OBSERVED_MULTI_EYE"


def inference_devices() -> tuple[str, str]:
    """Use the isolated CUDA runtime when it is available."""
    if torch.cuda.is_available():
        return "0", os.getenv("P_EYE_TRACKER_DEVICE", "cuda")
    return "cpu", "cpu"


def first_hard_scene_cut(frames: Path, start: int, end: int) -> int | None:
    """Return the first frame after a conservative full-frame hard cut."""
    previous = None
    for frame in range(start, end + 1):
        image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
        if image is None:
            return None
        gray = cv2.cvtColor(cv2.resize(image, (64, 64)), cv2.COLOR_BGR2GRAY)
        histogram = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(histogram, histogram)
        if previous is not None:
            difference = float(np.mean(cv2.absdiff(previous[0], gray)))
            correlation = float(cv2.compareHist(previous[1], histogram, cv2.HISTCMP_CORREL))
            # shortcut: only unmistakable hard cuts are blocked; validate a broader shot-boundary model before adding dissolves.
            if difference >= 50.0 and correlation <= 0.5:
                return frame
        previous = gray, histogram
    return None


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def full_pool(x1: dict) -> dict:
    return build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))


def pose_sidecar_temporal_launch_anchor(
    multi_eye_options: dict, direct_options: dict, wrists: dict, event: int, fps: float
):
    """Use a corroborated hand-to-flight chain without weakening the strong-frame gate."""
    minimum_hand_frames = max(4, round(0.13 * fps))
    for start in range(event, event + 3):
        contact_frame = start - 1
        contact_candidates = direct_options.get(contact_frame) or []
        if not contact_candidates:
            continue
        for contact in sorted(
            contact_candidates,
            key=lambda item: math.hypot(
                item.center_x - wrists[contact_frame][0], item.center_y - wrists[contact_frame][1]
            ) / max(item.short_side or 1.0, 1.0),
        ):
            previous = contact
            hand_run = 1
            for frame in range(contact_frame - 1, contact_frame - minimum_hand_frames, -1):
                candidates = direct_options.get(frame) or []
                candidates = [
                    item for item in candidates
                    if math.hypot(item.center_x - previous.center_x, item.center_y - previous.center_y)
                    <= 2.5 * max(item.short_side or 1.0, previous.short_side or 1.0, 1.0)
                ]
                if not candidates:
                    break
                previous = min(
                    candidates,
                    key=lambda item: math.hypot(
                        item.center_x - wrists[frame][0], item.center_y - wrists[frame][1]
                    ) / max(item.short_side or 1.0, 1.0),
                )
                hand_run += 1
            if hand_run < minimum_hand_frames:
                continue

            path = [contact]
            previous_wrist_distance = math.hypot(
                contact.center_x - wrists[contact_frame][0], contact.center_y - wrists[contact_frame][1]
            ) / max(contact.short_side or 1.0, 1.0)
            velocity = None
            gap_used = False
            for frame in range(start, start + 6):
                candidates = []
                for item in multi_eye_options.get(frame) or []:
                    dx = item.center_x - path[-1].center_x
                    dy = item.center_y - path[-1].center_y
                    step = math.hypot(dx, dy) / max(item.short_side or 1.0, path[-1].short_side or 1.0, 1.0)
                    wrist_distance = math.hypot(
                        item.center_x - wrists[frame][0], item.center_y - wrists[frame][1]
                    ) / max(item.short_side or 1.0, 1.0)
                    if not 0.45 <= step <= 2.5 or wrist_distance < previous_wrist_distance + 0.25:
                        continue
                    if velocity is not None:
                        denominator = math.hypot(*velocity) * math.hypot(dx, dy)
                        if denominator <= 0 or (velocity[0] * dx + velocity[1] * dy) / denominator < 0.75:
                            continue
                    candidates.append((item.detector_score, item.raw_confidence, wrist_distance, item, (dx, dy)))
                if not candidates:
                    if not gap_used:
                        gap_used = True
                        continue
                    break
                _, _, previous_wrist_distance, item, velocity = max(candidates)
                path.append(item)
                if (
                    len(path) >= 4
                    and path[-1].raw_confidence >= 0.45
                    and path[-1].detector_score >= 0.75
                ):
                    return path[1].frame_index, path[1], event, fps, "pose_sidecar_temporal_launch"
    return None


def pose_gap_launch_anchor(
    pools: dict, pose_frames: list[dict], event: int, fps: float, require_pose_gap: bool = True,
):
    """Recover an upward multi-eye launch when pose disappears exactly at release."""
    rows = {int(row["frame_index"]): row.get("pose") or {} for row in pose_frames}
    valid = {
        frame for frame, pose in rows.items()
        if len(pose.get("keypoints") or []) > 10
        and sum(float(value) >= 0.30 for value in (
            pose.get("confidence") or pose.get("keypoint_confidence") or []
        )) >= 5
    }
    for contact_frame in range(event - 1, max(-1, event - round(0.7 * fps)), -1):
        if contact_frame not in valid or (
            require_pose_gap and any(contact_frame + offset in valid for offset in (1, 2, 3))
        ):
            continue
        pose = rows[contact_frame]
        confidence = pose.get("confidence") or pose.get("keypoint_confidence") or []
        wrists = [
            pose["keypoints"][index]
            for index in (9, 10)
            if index < len(confidence) and float(confidence[index]) >= 0.30
        ]
        if not wrists:
            continue
        contacts = [
            candidate for candidate in pools.get(contact_frame, [])
            if len(candidate.sources) >= 2 and min(
                math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1])
                for wrist in wrists
            ) <= 2.5 * max(candidate.short_side or 1.0, 1.0)
        ]
        for contact in contacts:
            path = [contact]
            velocity = None
            for frame in range(contact_frame + 1, contact_frame + round(0.4 * fps) + 1):
                previous = path[-1]
                elapsed = frame - previous.frame_index
                options = []
                for candidate in pools.get(frame, []):
                    if len(candidate.sources) < 2:
                        continue
                    dx = candidate.center_x - previous.center_x
                    dy = candidate.center_y - previous.center_y
                    step = math.hypot(dx, dy) / max(
                        candidate.short_side or 1.0, previous.short_side or 1.0, 1.0
                    )
                    if not 0.35 * elapsed <= step <= 2.5 * elapsed:
                        continue
                    if velocity is not None:
                        denominator = math.hypot(*velocity) * math.hypot(dx, dy)
                        if denominator <= 0 or (velocity[0] * dx + velocity[1] * dy) / denominator < 0.80:
                            continue
                    options.append((candidate.detector_score, candidate.raw_confidence, candidate, (dx, dy)))
                if options:
                    _, _, candidate, velocity = max(options)
                    path.append(candidate)
            flight = path[1:]
            strong = [
                candidate for candidate in flight
                if candidate.raw_confidence >= 0.45 and candidate.detector_score >= 0.75
            ]
            scale = max(contact.short_side or 1.0, 1.0)
            if (
                len(path) >= 6
                and len(strong) >= 3
                and flight[0].frame_index <= contact_frame + 2
                and contact.center_y - strong[0].center_y >= 1.5 * scale
                and math.hypot(
                    path[-1].center_x - contact.center_x,
                    path[-1].center_y - contact.center_y,
                ) >= 5.0 * scale
            ):
                return strong[0].frame_index, strong[0], contact_frame + 1, fps, "pose_gap_launch"
    return None


def pose_pool_launch_anchor(pools: dict, pose_frames: list[dict], fps: float):
    """Bootstrap a missing X2 event from an existing wrist-linked launch path."""
    poses = {int(row["frame_index"]): row.get("pose") or {} for row in pose_frames}
    valid_frames = sorted(
        int(row["frame_index"])
        for row in pose_frames
        if len((row.get("pose") or {}).get("keypoints") or []) > 10
    )
    for contact_frame in reversed(valid_frames):
        local = [poses.get(frame) or {} for frame in range(contact_frame - 2, contact_frame + 3)]
        shooter_ids = {pose.get("shooter_track_id") for pose in local}
        if (
            None in shooter_ids
            or len(shooter_ids) != 1
            or any(
                (pose.get("person_count") != 1 and pose.get("selection") != "qualified_product_pose_context")
                or pose.get("identity_break")
                or float(pose.get("shooter_selection_confidence") or 0) < 0.80
                for pose in local
            )
        ):
            continue
        anchor = pose_gap_launch_anchor(
            pools, pose_frames, contact_frame + 1, fps, require_pose_gap=False,
        )
        if anchor is not None:
            return (*anchor[:4], "pose_pool_launch")
    return None


def pose_pool_release_epoch(
    pose_frames: list[dict], identity: dict, anchor_frame: int, release_hint: int | None = None,
) -> dict | None:
    """Decode the hand-ball boundary instead of treating a strong ball box as release."""
    # A clear flight box can be later than launch; retain the wrist-linked contact search.
    search_center = min(anchor_frame, release_hint) if isinstance(release_hint, int) else anchor_frame
    attempts = [
        _decode_release_attempt(
            pose_frames, identity, side, "pose",
            max(0, search_center - 8), anchor_frame + 20,
        )
        for side in ("left", "right")
    ]
    valid = [
        attempt for attempt in attempts
        if attempt.get("valid_epoch")
        and isinstance(attempt.get("last_contact"), int)
        and isinstance(attempt.get("strict_frame"), int)
    ]
    if not valid:
        return None
    return min(
        valid,
        key=lambda attempt: (
            abs(int(attempt["strict_frame"]) - anchor_frame),
            int(attempt["strict_frame"]) - int(attempt["last_contact"]),
            float(attempt.get("minimum_wrist_ball_distance_diameters") or 100.0),
        ),
    )


def reconcile_release_pose_interval(
    identity: dict, release: dict, pose_frames: list[dict], qualification: dict,
) -> tuple[dict, dict | None]:
    """Keep overlapping pose estimates as an interval, not an early exact boundary."""
    summary = release.get("summary") or {}
    epoch = summary.get("release_epoch_frames") or []
    strict = summary.get("strict_release_frame")
    if (
        qualification.get("status") != "AVAILABLE"
        or len(epoch) != 2 or not all(isinstance(frame, int) for frame in epoch)
        or not isinstance(strict, int) or strict != epoch[1]
    ):
        return release, None
    trusted = summary.get('trusted_flight_frames') or []
    if len(trusted) != 2 or not all(isinstance(frame, int) for frame in trusted):
        return release, None
    poses = {row['frame_index']: row.get('pose') or {} for row in pose_frames}
    if poses.get(strict, {}).get('selection') == 'qualified_product_pose_context':
        track = {row['frame_index']: row for row in identity.get('track') or []}
        distances = {}
        for frame in range(strict, strict + 7):
            ball, pose = track.get(frame), poses.get(frame) or {}
            points, scores = pose.get('keypoints') or [], pose.get('confidence') or []
            if not ball or ball.get('observation_type') != DIRECT_MULTI_EYE or len(points) < 11 or len(scores) < 11:
                continue
            if min(float(scores[9]), float(scores[10])) < .3:
                continue
            distances[frame] = min(math.dist((ball['center_x_px'],ball['center_y_px']), points[i][:2])
                                   for i in (9,10)) / max(float(ball.get('apparent_short_side_px') or 0),1)
        near = [frame for frame, distance in distances.items() if distance <= 1]
        if len(near) >= 2:
            contact = max(near)
            separated = next((frame for frame in range(contact+1, strict+5)
                              if all(distances.get(i,0) >= 2 for i in range(frame,frame+3))), None)
            if separated and 0 < separated-contact <= 3 and separated < trusted[1]:
                adjusted = copy.deepcopy(release)
                adjusted['summary'].update(strict_release_frame=separated,
                    last_likely_contact_frame=contact, release_epoch_frames=[contact,separated],
                    trusted_flight_frames=[separated+1, trusted[1]])
                if tf_gate(identity,adjusted).get('status') == 'AVAILABLE':
                    return adjusted, {'status':'PRODUCT_TWO_WRIST_RELEASE_INTERVAL',
                                      'original_epoch':epoch,'release_epoch_frames':[contact,separated]}
    attempt = pose_pool_release_epoch(pose_frames, identity, strict)
    if not attempt or not (
        epoch[0] <= attempt["last_contact"] <= strict < attempt["strict_frame"]
    ):
        return release, None
    upper = int(attempt["strict_frame"])
    trusted = summary.get("trusted_flight_frames") or []
    if len(trusted) != 2 or not all(isinstance(frame, int) for frame in trusted) or upper >= trusted[1]:
        return release, None
    adjusted = copy.deepcopy(release)
    adjusted["summary"].update(
        strict_release_frame=upper,
        release_epoch_frames=[epoch[0], upper],
        trusted_flight_frames=[upper + 1, trusted[1]],
    )
    if tf_gate(identity, adjusted).get("status") != "AVAILABLE":
        return release, None
    return adjusted, {
        "status": "OVERLAPPING_POSE_RELEASE_INTERVAL_UNION",
        "original_epoch": epoch,
        "product_pose_epoch": [attempt["last_contact"], upper],
        "release_epoch_frames": [epoch[0], upper],
    }


def pose_sidecar_anchor(
    x2: dict, pools: dict, pose_frames: list[dict], release_hint: int | None = None
):
    """Recover a strong hand-linked anchor when X2 has no pre-release wrist rows."""
    human_ball = x2.get("human_ball_release") or {}
    release_pose = human_ball.get("release_pose") or {}
    event = release_pose.get("pose_only_frame") or (x2.get("summary") or {}).get("pose_only_release_frame")
    side = release_pose.get("shooting_side")
    if event is None or side not in {"left", "right"}:
        return None
    event = int(event)
    summary = x2.get("summary") or {}
    strict = summary.get("strict_release_frame")
    window_start = event - 9
    window_end = event + 4
    if strict is not None and 3 <= abs(event - int(strict)) <= 15:
        window_start = min(window_start, int(strict) - 3)
    if release_hint is not None:
        window_start = min(window_start, int(release_hint) - 12)
        window_end = max(window_end, int(release_hint) + 5)
    wrist_index = 9 if side == "left" else 10
    options = {}
    direct_options = {}
    multi_eye_options = {}
    wrists = {}
    for row in pose_frames:
        frame = int(row["frame_index"])
        if not window_start <= frame <= window_end:
            continue
        pose = row.get("pose") or {}
        xy = pose.get("keypoints") or []
        confidence = pose.get("confidence") or pose.get("keypoint_confidence") or []
        if wrist_index >= len(xy) or wrist_index >= len(confidence) or confidence[wrist_index] < 0.30:
            continue
        wrist = xy[wrist_index]
        wrists[frame] = wrist
        multi_eye_options[frame] = [
            candidate for candidate in pools.get(frame, []) if len(candidate.sources) >= 2
        ]
        direct_options[frame] = [
            candidate for candidate in multi_eye_options[frame]
            if math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1])
                <= 2.5 * max(candidate.short_side or 1.0, 1.0)
        ]
        options[frame] = [
            candidate for candidate in direct_options[frame]
            if candidate.raw_confidence >= 0.50 and candidate.detector_score >= 0.75
        ]
    pairs = [
        (frame, first)
        for frame, candidates in options.items()
        if event - 9 <= frame < event
        for first in candidates
        for second in options.get(frame + 1, [])
        if math.hypot(first.center_x - second.center_x, first.center_y - second.center_y)
            <= 2.0 * max(first.short_side or 1.0, second.short_side or 1.0, 1.0)
    ]
    fps = float(human_ball.get("fps") or 30.0)
    def temporal_launch():
        search_events = list(range(max(0, int(release_hint) - 2), int(release_hint) + 3)) \
            if release_hint is not None else []
        if strict is not None and 3 <= abs(event - int(strict)) <= 15:
            search_events.extend(range(min(event, int(strict)), max(event, int(strict)) + 1))
        search_events.append(event)
        for candidate_event in dict.fromkeys(search_events):
            anchor = pose_sidecar_temporal_launch_anchor(
                multi_eye_options, direct_options, wrists, candidate_event, fps
            )
            if anchor is not None:
                return anchor
        return pose_gap_launch_anchor(
            pools, pose_frames, int(release_hint) if release_hint is not None else event, fps
        )

    if pairs:
        frame, candidate = max(pairs, key=lambda item: (item[0], item[1].raw_confidence))
        return frame, candidate, event, fps

    minimum_sequence = max(3, round(0.2 * fps))
    if (
        strict is None
        or abs(int(strict) - event) > 2
        or summary.get("trusted_flight_status") != "AVAILABLE"
    ):
        return temporal_launch()
    sequence = []
    next_candidate = None
    for frame in range(event, event - minimum_sequence, -1):
        candidates = direct_options.get(frame) or []
        if next_candidate is not None:
            candidates = [
                candidate for candidate in candidates
                if math.hypot(
                    candidate.center_x - next_candidate.center_x,
                    candidate.center_y - next_candidate.center_y,
                ) <= 2.0 * max(candidate.short_side or 1.0, next_candidate.short_side or 1.0, 1.0)
            ]
        if not candidates:
            return temporal_launch()
        next_candidate = max(candidates, key=lambda item: (item.detector_score, item.raw_confidence))
        sequence.append(next_candidate)
    if max(candidate.detector_score for candidate in sequence) < 0.75:
        return temporal_launch()
    if int(summary.get("trusted_flight_point_count") or 0) < minimum_sequence:
        strict_candidates = [
            candidate for candidate in direct_options.get(int(strict), [])
            if candidate.raw_confidence >= 0.50
            and candidate.detector_score >= 0.75
            and math.hypot(
                candidate.center_x - sequence[0].center_x,
                candidate.center_y - sequence[0].center_y,
            ) <= 2.0 * max(candidate.short_side or 1.0, sequence[0].short_side or 1.0, 1.0)
        ]
        if not strict_candidates:
            return temporal_launch()
        candidate = max(strict_candidates, key=lambda item: (item.detector_score, item.raw_confidence))
        return int(strict), candidate, event, fps
    return event, sequence[0], event, fps


def product_release_pose_anchor(
    pools: dict, release_hint: int | None, release_pose: dict | None, fps: float = 30.0,
    alternate_release_hint: int | None = None,
):
    """Bridge a missing research pose only through the product shooter's wrists."""
    if release_hint is None or not release_pose:
        return None
    wrists = [
        (float(item["x"]), float(item["y"]))
        for item in release_pose.get("keypoints") or []
        if item.get("name") in {"left_wrist", "right_wrist"}
        and float(item.get("confidence") or 0) >= 0.50
    ]
    if not wrists:
        return None

    def wrist_distance(candidate) -> float:
        return min(
            math.hypot(candidate.center_x - x, candidate.center_y - y)
            for x, y in wrists
        ) / max(candidate.short_side or 1.0, 1.0)

    hints = dict.fromkeys(
        int(item) for item in (release_hint, alternate_release_hint) if item is not None
    )
    for hint in hints:
        strong = [
            candidate
            for frame in range(hint + 1, hint + 5)
            for candidate in pools.get(frame, [])
            if len(candidate.sources) >= 2
            and candidate.raw_confidence >= 0.50
            and candidate.detector_score >= 0.75
        ]
        for anchor in sorted(strong, key=lambda item: item.frame_index):
            path = [anchor]
            for frame in range(anchor.frame_index - 1, max(-1, hint - 6), -1):
                previous = path[-1]
                candidates = [
                    candidate for candidate in pools.get(frame, [])
                    if len(candidate.sources) >= 2
                    and math.hypot(
                        candidate.center_x - previous.center_x,
                        candidate.center_y - previous.center_y,
                    ) <= 2.5 * max(candidate.short_side or 1.0, previous.short_side or 1.0, 1.0)
                ]
                if not candidates:
                    break
                path.append(min(candidates, key=lambda item: (
                    wrist_distance(item),
                    math.hypot(item.center_x - previous.center_x, item.center_y - previous.center_y),
                )))
            path.reverse()
            contact = min(
                (item for item in path if item.frame_index <= hint),
                key=wrist_distance,
                default=None,
            )
            if contact is None or len(path) < 5 or wrist_distance(contact) > 2.0:
                continue
            scale = max(contact.short_side or 1.0, anchor.short_side or 1.0, 1.0)
            if (
                wrist_distance(anchor) < 3.0
                or math.hypot(anchor.center_x - contact.center_x, anchor.center_y - contact.center_y) < 2.5 * scale
            ):
                continue
            launch_path = [item for item in path if item.frame_index >= contact.frame_index]
            steps = [
                (right.center_x - left.center_x, right.center_y - left.center_y)
                for left, right in zip(launch_path, launch_path[1:])
            ]
            if any(
                (a[0] * b[0] + a[1] * b[1])
                / max(math.hypot(*a) * math.hypot(*b), 1e-6) < 0.50
                for a, b in zip(steps, steps[1:])
            ):
                continue
            return anchor.frame_index, anchor, hint, fps, "product_release_pose_launch"
    return None


def product_release_pose_epoch_bridge(
    identity: dict, release: dict, release_hint: int | None, release_pose: dict | None,
) -> tuple[dict, dict | None]:
    """Resolve a conflicting release only with wrist contact and strong direct flight."""
    if release_hint is None or not release_pose:
        return release, None
    summary = release.get("summary") or {}
    strict = summary.get("strict_release_frame")
    epoch = summary.get("release_epoch_frames") or []
    if (
        not isinstance(strict, int)
        or len(epoch) != 2
        or not all(isinstance(frame, int) for frame in epoch)
    ):
        return release, None
    strict_near_hint = abs(strict - int(release_hint)) <= 3
    if strict_near_hint and epoch[1] - epoch[0] <= 2:
        return release, None
    wrists = [
        (float(item["x"]), float(item["y"]))
        for item in release_pose.get("keypoints") or []
        if item.get("name") in {"left_wrist", "right_wrist"}
        and float(item.get("confidence") or 0) >= 0.50
    ]
    track = {int(item["frame_index"]): item for item in identity.get("track") or []}
    primary_event = strict if (
        strict_near_hint
        and track.get(strict, {}).get("is_strong_anchor")
        and track.get(strict, {}).get("observation_type") == DIRECT_MULTI_EYE
    ) else int(release_hint)
    events = [primary_event]
    if not strict_near_hint:
        events.extend((int(release_hint) - 1, int(release_hint) + 1))
    if not wrists:
        return release, None
    distance = lambda item: min(
        math.hypot(float(item["center_x_px"]) - x, float(item["center_y_px"]) - y)
        for x, y in wrists
    ) / max(float(item.get("apparent_short_side_px") or 0), 1.0)
    for event in events:
        contact = track.get(event - 1)
        flight = [track.get(frame) for frame in range(event, event + 4)]
        if contact is None or any(item is None for item in flight):
            continue
        if any(item.get("observation_type") != DIRECT_MULTI_EYE for item in [contact, *flight]):
            continue
        if (
            len(set(contact.get("sources") or [])) < 2
            or float(contact.get("detector_score") or 0) < 0.75
            or not flight[0].get("is_strong_anchor")
            or float(flight[0].get("raw_confidence") or 0) < 0.50
            or float(flight[0].get("detector_score") or 0) < 0.75
        ):
            continue
        contact_distance, launch_distance = distance(contact), distance(flight[0])
        scale = max(float(item.get("apparent_short_side_px") or 0) for item in flight)
        flight_span = math.hypot(
            float(flight[-1]["center_x_px"]) - float(flight[0]["center_x_px"]),
            float(flight[-1]["center_y_px"]) - float(flight[0]["center_y_px"]),
        ) / max(scale, 1.0)
        if contact_distance > 2.5 or launch_distance < contact_distance + 0.5 or flight_span < 2.0:
            continue
        bridged = copy.deepcopy(release)
        bridged_summary = bridged.setdefault("summary", {})
        bridged_summary.update({
            "last_likely_contact_frame": event - 1,
            "strict_release_frame": event,
            "release_epoch_frames": [event - 1, event],
            "trusted_flight_frames": [event + 1, min(event + 16, max(track))],
            "trusted_flight_status": "AVAILABLE",
        })
        return bridged, {
            "status": "PRODUCT_RELEASE_POSE_EPOCH_BRIDGE",
            "original_release_frame": strict,
            "release_frame": event,
            "contact_distance_diameters": round(contact_distance, 4),
            "launch_distance_diameters": round(launch_distance, 4),
            "flight_span_diameters": round(flight_span, 4),
        }
    return release, None


def track_from_anchor(model, frames: Path, anchor, end: int) -> dict[int, dict]:
    state = None
    trace = {}
    for frame_index in range(int(anchor[0]), end + 1):
        image = cv2.imread(str(frames / f"frame_{frame_index:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(frames / f"frame_{frame_index:06d}.jpg")
        query = np.asarray([[anchor[1].center_x, anchor[1].center_y]], dtype=np.float32) if state is None else None
        points, visible, state = model.track_frame(image, query, state)
        trace[frame_index] = {"xy": points[0].astype(float).tolist(), "visible": bool(visible[0])}
    return trace


def late_strong_flight_anchor(release: dict, pools: dict):
    """Find a strong late-flight seed only near an existing strict event."""
    strict = (release.get("summary") or {}).get("strict_release_frame")
    if not isinstance(strict, int):
        return None
    fps = float((release.get("human_ball_release") or {}).get("fps") or 30.0)
    pose_only = (release.get("human_ball_release") or {}).get("release_pose", {}).get("pose_only_frame")
    if isinstance(pose_only, int) and abs(strict - pose_only) > round(1.5 * fps):
        return None
    options = [
        candidate
        for frame in range(strict - 1, strict + 5)
        for candidate in pools.get(frame, [])
        if candidate.raw_confidence >= 0.50
        and candidate.detector_score >= 0.75
        and len(candidate.sources) >= 2
    ]
    if not options:
        return None
    candidate = max(options, key=lambda item: (item.detector_score, item.raw_confidence))
    return candidate.frame_index, candidate, strict, fps, "late_strong_reverse_correspondence"


def track_from_anchor_reverse(model, frames: Path, anchor, start: int) -> dict[int, dict]:
    state = None
    trace = {}
    for frame_index in range(int(anchor[0]), start - 1, -1):
        image = cv2.imread(str(frames / f"frame_{frame_index:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(frames / f"frame_{frame_index:06d}.jpg")
        query = np.asarray([[anchor[1].center_x, anchor[1].center_y]], dtype=np.float32) if state is None else None
        points, visible, state = model.track_frame(image, query, state)
        trace[frame_index] = {"xy": points[0].astype(float).tolist(), "visible": bool(visible[0])}
    return trace


def reverse_correspondence_bridge(
    release: dict, pools: dict, pose_frames: list[dict], anchor, trace: dict[int, dict],
):
    """Admit a late strong ball only when reverse correspondence reaches the shooter's hand."""
    anchor_scale = max(float(anchor[1].short_side or 1.0), 1.0)
    matched = {}
    for frame, tap in trace.items():
        options = []
        for candidate in pools.get(frame, []):
            size_ratio = float(candidate.short_side or 0) / anchor_scale
            distance = math.hypot(candidate.center_x - tap["xy"][0], candidate.center_y - tap["xy"][1])
            if 0.50 <= size_ratio <= 2.0 and distance <= 2.0 * max(candidate.short_side or 1.0, anchor_scale):
                options.append((distance, -len(candidate.sources), -candidate.detector_score, candidate))
        if options:
            matched[frame] = min(options, key=lambda row: row[:3])[3]

    wrists = {}
    for row in pose_frames:
        pose = row.get("pose") or {}
        keypoints = pose.get("keypoints") or []
        confidence = pose.get("confidence") or pose.get("keypoint_confidence") or []
        valid = [
            keypoints[index] for index in (9, 10)
            if index < len(keypoints) and index < len(confidence) and float(confidence[index]) >= 0.30
        ]
        if valid:
            wrists[int(row["frame_index"])] = valid
    contacts = []
    for frame, candidate in matched.items():
        if frame >= anchor[0] - 6 or frame not in wrists:
            continue
        distance = min(
            math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1])
            for wrist in wrists[frame]
        ) / max(candidate.short_side or 1.0, 1.0)
        if distance <= 2.5:
            contacts.append(frame)
    if not contacts:
        return None
    contact = max(contacts)
    if sum(frame in matched for frame in range(contact - 2, contact + 1)) < 3:
        return None

    flight = [matched[frame] for frame in sorted(matched) if frame > contact]
    direct_multi = [candidate for candidate in flight if len(candidate.sources) >= 2]
    if len(direct_multi) < 12 or len(direct_multi) / max(len(flight), 1) < 0.80:
        return None
    first_flight = min(candidate.frame_index for candidate in flight)
    if anchor[0] - first_flight < round(0.4 * anchor[3]):
        return None
    span = math.hypot(
        anchor[1].center_x - flight[0].center_x,
        anchor[1].center_y - flight[0].center_y,
    ) / anchor_scale
    if span < 10.0:
        return None

    wrist = min(
        wrists[contact],
        key=lambda point: math.hypot(matched[contact].center_x - point[0], matched[contact].center_y - point[1]),
    )
    separation = []
    for frame in (contact, contact + 1, contact + 3, contact + 6):
        if frame not in trace:
            return None
        separation.append(math.hypot(trace[frame]["xy"][0] - wrist[0], trace[frame]["xy"][1] - wrist[1]) / anchor_scale)
    if separation[-1] < separation[0] + 5.0 or separation[-1] <= separation[-2]:
        return None

    identity = {"track": []}
    for frame in sorted(matched):
        item = _candidate_track_item(matched[frame])
        item["is_strong_anchor"] = frame == anchor[0]
        item["evidence"].append({
            "source": "tapnext_reverse_correspondence",
            "role": "late_strong_ball_linked_back_to_shooting_hand",
            "tracker_visible": bool(trace[frame].get("visible")),
        })
        identity["track"].append(item)
    bridged = copy.deepcopy(release)
    summary = bridged.setdefault("summary", {})
    summary.update({
        "last_likely_contact_frame": contact,
        "strict_release_frame": contact + 1,
        "release_epoch_frames": [contact, contact + 1],
        "trusted_flight_frames": [first_flight, anchor[0]],
        "trusted_flight_status": "AVAILABLE",
    })
    qualification = {
        "status": "AVAILABLE",
        "reason": "late_strong_ball_reverse_correspondence_to_shooting_hand",
        "direct_flight_count": len(flight),
        "direct_multi_eye_fraction": round(len(direct_multi) / len(flight), 4),
        "flight_span_diameters": round(span, 4),
    }
    detail = [{
        "status": "LATE_STRONG_BALL_REVERSE_CORRESPONDENCE",
        "anchor_frame": int(anchor[0]),
        "contact_frame": contact,
        "release_frame": contact + 1,
        "direct_flight_count": len(flight),
    }]
    return identity, bridged, qualification, detail


def extend_direct_hand_prefix(
    identity: dict, x2: dict, pools: dict, pose_frames: list[dict] | None = None
) -> tuple[dict, list[dict]]:
    """Add earlier held-ball observations backed by a detector and the shooting hand."""
    chosen = {int(item["frame_index"]): item for item in identity.get("track") or []}
    if not chosen:
        return identity, []
    anchor_frame = min((
        int(item["frame"]) for item in (identity.get("recovery_v3_gap_aware") or {}).get("detail", [])
        if item.get("status") == "STRONG_MULTI_EYE_HAND_ANCHOR"
    ), default=min(chosen))
    launch_history = [(frame, chosen[frame]) for frame in sorted(chosen) if frame >= anchor_frame][:2]
    _, wrists = wrist_track_from_x2(x2)
    pose_wrists = {}
    for row in pose_frames or []:
        pose = row.get("pose") or {}
        keypoints = pose.get("keypoints") or []
        confidence = pose.get("confidence") or pose.get("keypoint_confidence") or []
        valid = [
            tuple(map(float, keypoints[index][:2]))
            for index in (9, 10)
            if index < len(keypoints) and (index >= len(confidence) or float(confidence[index]) >= 0.30)
        ]
        if valid:
            pose_wrists[int(row["frame_index"])] = valid
    config = PreReleaseRescueConfig()
    fusion_config = StateAwareFusionConfig()
    detail = []
    for frame in range(min(pools), min(chosen)):
        wrist_options = ([wrists[frame]] if frame in wrists else pose_wrists.get(frame, []))
        candidates = [
            item for item in pools.get(frame, [])
            if len(item.sources) >= fusion_config.override_support_min_sources
            and item.raw_confidence >= fusion_config.override_support_raw_confidence
        ]
        if not wrist_options or not candidates:
            continue
        options = sorted(
            [
                (
                min(math.hypot(item.center_x - wrist[0], item.center_y - wrist[1]) for wrist in wrist_options)
                / max(item.short_side or 1.0, 1.0),
                item,
                )
                for item in candidates
            ],
            key=lambda row: row[0],
        )
        if len(options) > 1 and options[1][0] - options[0][0] < fusion_config.ambiguity_margin:
            continue
        distance, candidate = options[0]
        if distance > config.alternative_near_distance_diameters:
            continue
        item = _candidate_track_item(candidate)
        item["evidence"].append({
            "source": "shooting_hand_relation",
            "role": "direct_hand_controlled_prefix",
            "normalized_hand_distance": round(distance, 6),
        })
        chosen[frame] = item
        detail.append({"frame": frame, "status": "DIRECT_HAND_CONTROLLED_PREFIX", "candidate_id": candidate.observation_id})
    # Wrist proximity must not steal an already-observed launch trajectory.
    if (
        len(launch_history) == 2
        and launch_history[1][0] == launch_history[0][0] + 1
        and all(item.get("observation_type") == DIRECT_MULTI_EYE for _, item in launch_history)
    ):
        history = [(-frame, item) for frame, item in reversed(launch_history)]
        anchor_frame = launch_history[0][0]
        for frame in range(anchor_frame - 1, max(-1, anchor_frame - 9), -1):
            older_frame, older = history[-2]
            previous_frame, previous = history[-1]
            options = []
            for candidate in pools.get(frame, []):
                if (
                    len(candidate.sources) < fusion_config.override_support_min_sources
                    or candidate.raw_confidence < fusion_config.override_support_raw_confidence
                ):
                    continue
                item = _candidate_track_item(candidate)
                if not _motion_consistent(history, -frame, item):
                    continue
                elapsed = previous_frame - older_frame
                gap = -frame - previous_frame
                predicted_x = previous["center_x_px"] + gap * (previous["center_x_px"] - older["center_x_px"]) / elapsed
                predicted_y = previous["center_y_px"] + gap * (previous["center_y_px"] - older["center_y_px"]) / elapsed
                residual = math.hypot(candidate.center_x - predicted_x, candidate.center_y - predicted_y) / max(candidate.short_side or 1.0, 1.0)
                options.append((residual, candidate, item))
            options.sort(key=lambda option: option[0])
            if not options or (
                len(options) > 1 and options[1][0] - options[0][0] < fusion_config.ambiguity_margin
            ):
                break
            _, candidate, item = options[0]
            item["evidence"].append({"source": "launch_motion_continuity", "role": "direct_launch_prefix"})
            chosen[frame] = item
            history = (history + [(-frame, item)])[-2:]
            detail.append({"frame": frame, "status": "DIRECT_LAUNCH_PREFIX", "candidate_id": candidate.observation_id})
    result = copy.deepcopy(identity)
    result["track"] = [chosen[frame] for frame in sorted(chosen)]
    return result, detail


def extend_strong_direct_suffix(identity: dict, pools: dict, trace: dict[int, dict]) -> tuple[dict, list[dict]]:
    """Continue after tracker visibility loss only when strong direct detector evidence agrees."""
    chosen = {int(item["frame_index"]): item for item in identity.get("track") or []}
    if not chosen or not trace:
        return identity, []
    config = StateAwareFusionConfig()
    detail = []
    for frame in range(max(chosen) + 1, max(trace) + 1):
        tap = trace.get(frame)
        if tap is None:
            break
        options = []
        for candidate in pools.get(frame) or []:
            if (
                candidate.raw_confidence < config.override_anchor_raw_confidence
                or candidate.detector_score < config.override_anchor_detector_score
                or len(candidate.sources) < config.override_anchor_min_sources
            ):
                continue
            distance = math.hypot(candidate.center_x - tap["xy"][0], candidate.center_y - tap["xy"][1])
            radius = MATCH_RADIUS_DIAMETERS * max(float(candidate.short_side or 1.0), 1.0)
            if distance > radius:
                continue
            agreement = math.exp(-distance / max(2.0 * float(candidate.short_side or 1.0), 1.0))
            options.append((agreement, candidate.detector_score, candidate.raw_confidence, candidate))
        if not options:
            detail.append({"frame": frame, "status": "WITHHELD_NO_STRONG_DIRECT_SUFFIX"})
            break
        agreement, _, _, candidate = max(options, key=lambda row: row[:3])
        item = _candidate_track_item(candidate)
        item["evidence"].append({
            "source": "tapnext_auto_anchor",
            "role": "additive_correspondence_after_visibility_loss",
            "agreement": round(agreement, 6),
            "tracker_visible": bool(tap.get("visible")),
            "tracker_point_used_as_identity": False,
        })
        chosen[frame] = item
        detail.append({
            "frame": frame,
            "status": "STRONG_DIRECT_SUFFIX_MATCH",
            "candidate_id": candidate.observation_id,
            "tracker_visible": bool(tap.get("visible")),
            "agreement": round(agreement, 6),
        })
    result = copy.deepcopy(identity)
    result["track"] = [chosen[frame] for frame in sorted(chosen)]
    return result, detail


def _detector_sources(item: dict) -> set[str]:
    return {
        str(evidence.get("source"))
        for evidence in item.get("evidence") or []
        if evidence.get("source") in {
            "current_general_ball", "release_ball_v2", "rf_detr_medium", "rf_detr_large"
        }
    }


def _motion_consistent(history: list[tuple[int, dict]], frame: int, item: dict) -> bool:
    if not history:
        return False
    previous_frame, previous = history[-1]
    gap = frame - previous_frame
    if gap < 1 or gap > 3:
        return False
    size = max(
        float(item.get("apparent_short_side_px") or 0),
        float(previous.get("apparent_short_side_px") or 0),
        1.0,
    )
    displacement = math.hypot(
        float(item["center_x_px"]) - float(previous["center_x_px"]),
        float(item["center_y_px"]) - float(previous["center_y_px"]),
    )
    if displacement > 4.0 * size * gap:
        return False
    if len(history) < 2:
        return True
    older_frame, older = history[-2]
    elapsed = max(previous_frame - older_frame, 1)
    predicted_x = float(previous["center_x_px"]) + gap * (
        float(previous["center_x_px"]) - float(older["center_x_px"])
    ) / elapsed
    predicted_y = float(previous["center_y_px"]) + gap * (
        float(previous["center_y_px"]) - float(older["center_y_px"])
    ) / elapsed
    residual = math.hypot(float(item["center_x_px"]) - predicted_x, float(item["center_y_px"]) - predicted_y)
    return residual <= 3.0 * size


def extend_motion_consistent_x1_suffix(identity: dict, x1: dict) -> tuple[dict, list[dict]]:
    """Reacquire a lost tracker only from a continuous multi-detector X1 path."""
    chosen = {int(item["frame_index"]): copy.deepcopy(item) for item in identity.get("track") or []}
    x1_by_frame = {int(item["frame_index"]): item for item in x1.get("track") or []}
    if len(chosen) < 2:
        return identity, []
    start = max(chosen) + 1
    bootstrap = [x1_by_frame.get(frame) for frame in range(start, start + 3)]
    history = [(frame, chosen[frame]) for frame in sorted(chosen)][-2:]
    if any(
        item is None
        or item.get("observation_type") != DIRECT_MULTI_EYE
        or len(_detector_sources(item)) < 2
        or not _motion_consistent(history + [
            (start + prior, bootstrap[prior]) for prior in range(index) if bootstrap[prior] is not None
        ], start + index, item)
        for index, item in enumerate(bootstrap)
    ):
        return identity, []

    detail: list[dict] = []
    history = [(frame, chosen[frame]) for frame in sorted(chosen)][-2:]
    for frame in range(start, max(x1_by_frame) + 1):
        item = x1_by_frame.get(frame)
        if (
            item is None
            or item.get("observation_type") != DIRECT_MULTI_EYE
            or len(_detector_sources(item)) < 2
            or not _motion_consistent(history, frame, item)
        ):
            detail.append({"frame": frame, "status": "X1_SUFFIX_WITHHELD"})
            continue
        accepted = copy.deepcopy(item)
        accepted.setdefault("evidence", []).append({
            "source": "x1_temporal_identity_fusion",
            "role": "post_tracker_multi_eye_reacquisition",
        })
        chosen[frame] = accepted
        history = (history + [(frame, accepted)])[-2:]
        detail.append({"frame": frame, "status": "X1_SUFFIX_REACQUIRED"})

    result = copy.deepcopy(identity)
    result["track"] = [chosen[frame] for frame in sorted(chosen)]
    return result, detail


def recover_supported_display_track(
    identity: dict, pools: dict, qualification: dict, release: dict
) -> tuple[list[dict], list[dict]]:
    """Keep weak detections only when an already-qualified track supports them.

    These points are display evidence. They never enter the direct identity track,
    release decoder, TrustedFlight gate, or metric measurement.
    """
    summary = release.get("summary") or {}
    strict_release = summary.get("strict_release_frame")
    trusted_flight = [frame for frame in (summary.get("trusted_flight_frames") or []) if frame is not None]
    if qualification.get("status") != "AVAILABLE" or strict_release is None:
        return [], []
    lifecycle_start = max(0, int(strict_release) - 15)
    lifecycle_end = int(trusted_flight[-1]) if trusted_flight else int(strict_release) + 16
    chosen = {
        int(item["frame_index"]): copy.deepcopy(item)
        for item in identity.get("track") or []
        if str(item.get("observation_type") or "").startswith("OBSERVED")
    }
    if len(chosen) < 2:
        return [], []

    recovered: dict[int, dict] = {}
    detail: list[dict] = []

    def candidate_is_eligible(candidate) -> bool:
        return len(candidate.sources) >= 2 and float(candidate.raw_confidence) >= 0.05

    def display_item(candidate, role: str, agreement: float) -> dict:
        item = _candidate_track_item(candidate)
        item["observation_type"] = "DISPLAY_SUPPORTED_LOW_EVIDENCE"
        item.setdefault("evidence", []).append({
            "source": "qualified_track_continuation",
            "role": role,
            "agreement": round(float(agreement), 6),
            "measurement_eligible": False,
        })
        return item

    # A weak point inside a short gap has independent support from both direct
    # endpoints. Keep it for display when it agrees with their interpolation.
    direct_frames = sorted(chosen)
    for left_frame, right_frame in zip(direct_frames, direct_frames[1:]):
        gap = right_frame - left_frame
        if gap <= 1 or gap > 4 or right_frame < lifecycle_start or left_frame > lifecycle_end:
            continue
        left, right = chosen[left_frame], chosen[right_frame]
        if len(left.get("sources") or _detector_sources(left)) < 2 or len(right.get("sources") or _detector_sources(right)) < 2:
            continue
        for frame in range(left_frame + 1, right_frame):
            if frame < lifecycle_start or frame > lifecycle_end:
                continue
            fraction = (frame - left_frame) / gap
            expected_x = float(left["center_x_px"]) * (1 - fraction) + float(right["center_x_px"]) * fraction
            expected_y = float(left["center_y_px"]) * (1 - fraction) + float(right["center_y_px"]) * fraction
            options = []
            for candidate in pools.get(frame) or []:
                if not candidate_is_eligible(candidate):
                    continue
                scale = max(
                    float(candidate.short_side or 0),
                    float(left.get("apparent_short_side_px") or 0),
                    float(right.get("apparent_short_side_px") or 0),
                    1.0,
                )
                residual = math.hypot(candidate.center_x - expected_x, candidate.center_y - expected_y)
                if residual > 2.0 * scale:
                    continue
                agreement = math.exp(-residual / scale)
                options.append((agreement, len(candidate.sources), candidate.detector_score, candidate))
            if not options:
                continue
            agreement, _, _, candidate = max(options, key=lambda row: row[:3])
            recovered[frame] = display_item(candidate, "bidirectional_short_gap", agreement)
            detail.append({
                "frame": frame,
                "status": "DISPLAY_LOW_EVIDENCE_BIDIRECTIONAL",
                "candidate_id": candidate.observation_id,
                "agreement": round(agreement, 6),
            })

    # A suffix has support from only one side, so require three consecutive
    # motion-consistent detector observations before showing any of them.
    start = max(chosen) + 1
    end = min(max(pools, default=max(chosen)), lifecycle_end)
    hypotheses: list[tuple[float, list[tuple[int, object, dict]]]] = [(0.0, [])]
    history_seed = [(frame, chosen[frame]) for frame in direct_frames][-2:]
    for frame in range(start, min(start + 3, end + 1)):
        expanded = []
        for path_score, path in hypotheses:
            history = history_seed + [
                (path_frame, _candidate_track_item(candidate))
                for path_frame, candidate, _ in path
            ]
            for candidate in pools.get(frame) or []:
                if not candidate_is_eligible(candidate):
                    continue
                item = _candidate_track_item(candidate)
                if not _motion_consistent(history, frame, item):
                    continue
                sources = len(candidate.sources)
                local = float(candidate.detector_score) + 0.08 * min(sources, 2)
                expanded.append((path_score + local, path + [(frame, candidate, item)]))
        hypotheses = sorted(expanded, key=lambda row: row[0], reverse=True)[:3]
        if not hypotheses:
            break
    if hypotheses and len(hypotheses[0][1]) == 3:
        best_path = hypotheses[0][1]
        history = history_seed[:]
        for frame, candidate, item in best_path:
            agreement = min(1.0, max(float(candidate.detector_score), 0.0))
            recovered[frame] = display_item(candidate, "three_frame_suffix_confirmation", agreement)
            history = (history + [(frame, item)])[-2:]
            detail.append({
                "frame": frame,
                "status": "DISPLAY_LOW_EVIDENCE_SUFFIX",
                "candidate_id": candidate.observation_id,
                "agreement": round(agreement, 6),
            })

        for frame in range(best_path[-1][0] + 1, end + 1):
            options = []
            for candidate in pools.get(frame) or []:
                if not candidate_is_eligible(candidate):
                    continue
                item = _candidate_track_item(candidate)
                if not _motion_consistent(history, frame, item):
                    continue
                options.append((len(candidate.sources), candidate.detector_score, candidate.raw_confidence, candidate, item))
            if not options:
                break
            _, _, _, candidate, item = max(options, key=lambda row: row[:3])
            agreement = min(1.0, max(float(candidate.detector_score), 0.0))
            recovered[frame] = display_item(candidate, "confirmed_suffix_continuation", agreement)
            history = (history + [(frame, item)])[-2:]
            detail.append({
                "frame": frame,
                "status": "DISPLAY_LOW_EVIDENCE_SUFFIX",
                "candidate_id": candidate.observation_id,
                "agreement": round(agreement, 6),
            })

    return [recovered[frame] for frame in sorted(recovered)], detail


def shot_action_gate(
    identity: dict, release: dict, pose_frames: list[dict], qualification: dict,
) -> dict:
    """Require body-relative launch evidence before calling a ball flight a shot."""
    if qualification.get("status") != "AVAILABLE":
        return qualification
    strict = (release.get("summary") or {}).get("strict_release_frame")
    if not isinstance(strict, int):
        return {"status": "WITHHELD", "reason": "shot_action_evidence_insufficient_ball_track"}
    poses = {int(item["frame_index"]): item.get("pose") or {} for item in pose_frames}
    required = (5, 6, 13, 14)

    def body_axis(frame: int):
        pose = poses.get(frame) or {}
        keypoints = pose.get("keypoints") or []
        confidence = pose.get("confidence") or []
        if (
            len(keypoints) <= max(required)
            or len(confidence) <= max(required)
            or any(float(confidence[index] or 0) < 0.50 for index in required)
        ):
            return None
        shoulders = [tuple(map(float, keypoints[index][:2])) for index in (5, 6)]
        knees = [tuple(map(float, keypoints[index][:2])) for index in (13, 14)]
        shoulder = tuple(sum(point[axis] for point in shoulders) / 2 for axis in (0, 1))
        knee = tuple(sum(point[axis] for point in knees) / 2 for axis in (0, 1))
        down = (knee[0] - shoulder[0], knee[1] - shoulder[1])
        span = math.hypot(*down)
        if span < 1.0:
            return None
        return shoulder, knees, (down[0] / span, down[1] / span), span

    axis = body_axis(strict)
    if axis is None:
        return {"status": "WITHHELD", "reason": "shot_action_evidence_insufficient_pose"}
    shoulder, knees, down, body_span = axis
    track = {int(item["frame_index"]): item for item in identity.get("track") or []}
    ball = track.get(strict)
    if (
        ball is None
        or not str(ball.get("observation_type") or "").startswith("OBSERVED")
        or float(ball.get("apparent_short_side_px") or 0) <= 0
    ):
        return {"status": "WITHHELD", "reason": "shot_action_evidence_insufficient_ball_track"}

    def relative_to_knees(item: dict, frame_axis) -> float:
        frame_shoulder, frame_knees, frame_down, frame_span = frame_axis
        project = lambda point: (
            (float(point[0]) - frame_shoulder[0]) * frame_down[0]
            + (float(point[1]) - frame_shoulder[1]) * frame_down[1]
        )
        return (
            project((item["center_x_px"], item["center_y_px"]))
            - max(project(point) for point in frame_knees)
        ) / frame_span

    ball_xy = (float(ball["center_x_px"]), float(ball["center_y_px"]))
    release_height = relative_to_knees(ball, axis)
    fps = float((release.get("human_ball_release") or {}).get("fps") or 30.0)
    timestamp = lambda item: float(item.get("timestamp") or item["frame_index"] / fps)
    if release_height > 0:
        low_support = 0.0
        low_values = [release_height]
        start_time = timestamp(ball)
        for frame, item in sorted(track.items()):
            elapsed = timestamp(item) - start_time
            if frame <= strict:
                continue
            if elapsed > PROVISIONAL_MINIMUM_SUPPORT_SECONDS + 1e-9:
                break
            frame_axis = body_axis(frame)
            if (
                frame_axis is None
                or not str(item.get("observation_type") or "").startswith("OBSERVED")
            ):
                break
            low_value = relative_to_knees(item, frame_axis)
            if low_value <= 0:
                break
            low_values.append(low_value)
            low_support = elapsed
        if low_support < PROVISIONAL_MINIMUM_SUPPORT_SECONDS / 2:
            return {
                "status": "WITHHELD",
                "reason": "shot_action_low_release_evidence_inconclusive",
                "low_release_support_seconds": round(low_support, 4),
            }
        return {
            "status": "WITHHELD",
            "reason": "release_candidate_below_knees_consistent_with_dribble",
            "minimum_below_knee_body_spans": round(min(low_values), 4),
            "low_release_support_seconds": round(low_support, 4),
        }
    release_from_shoulder = (
        (ball_xy[0] - shoulder[0]) * down[0]
        + (ball_xy[1] - shoulder[1]) * down[1]
    ) / body_span
    if release_from_shoulder > 0:
        return {
            "status": "WITHHELD",
            "reason": "release_candidate_below_shoulders_outside_ordinary_shot_scope",
            "release_below_shoulder_body_spans": round(release_from_shoulder, 4),
        }
    scale = float(ball["apparent_short_side_px"])
    post_release = [item for frame, item in sorted(track.items()) if frame > strict]
    if not post_release:
        return {"status": "WITHHELD", "reason": "shot_action_evidence_insufficient_ball_track"}
    start_time = timestamp(post_release[0])
    flight = [
        item for item in post_release
        if timestamp(item) - start_time <= PROVISIONAL_MINIMUM_SUPPORT_SECONDS + 1e-9
        and str(item.get("observation_type") or "").startswith("OBSERVED")
    ]
    if not flight:
        return {"status": "WITHHELD", "reason": "shot_action_evidence_insufficient_ball_track"}
    upward = max(-(
        (float(item["center_x_px"]) - ball_xy[0]) * down[0]
        + (float(item["center_y_px"]) - ball_xy[1]) * down[1]
    ) / scale for item in flight)
    if upward < 0.50:
        return {
            "status": "WITHHELD",
            "reason": "release_candidate_has_no_upward_shot_flight",
            "upward_flight_diameters": round(upward, 4),
        }
    result = copy.deepcopy(qualification)
    result.update({
        "reason": "direct_ball_and_shot_action_evidence_sufficient",
        "shot_action_gate_version": "body-relative-v2-timebase",
        "release_below_knee_body_spans": round(release_height, 4),
        "upward_flight_diameters": round(upward, 4),
    })
    return result


def direct_top_exit_track(
    identity: dict,
    proposed: dict,
    pose_frames: list[dict],
    pose_frame: int,
    attempt: dict,
    qualification: dict,
) -> list[dict]:
    proposed_strict = (proposed.get("summary") or {}).get("strict_release_frame")
    last_contact = attempt.get("last_contact")
    local_poses = [
        item.get("pose") or {} for item in pose_frames
        if abs(int(item.get("frame_index", -1000)) - pose_frame) <= 2
    ]
    shooter_ids = {item.get("shooter_track_id") for item in local_poses}
    attempt_states = attempt.get("states") or {}
    contact_state = (
        attempt_states.get(last_contact)
        if isinstance(attempt_states, dict)
        else next((item for item in attempt_states if item.get("frame") == last_contact), None)
    ) or {}
    track = []
    for item in sorted(identity.get("track") or [], key=lambda value: int(value["frame_index"])):
        frame = int(item["frame_index"])
        if not isinstance(proposed_strict, int) or frame < proposed_strict:
            continue
        strong_direct = (
            item.get("observation_type") == DIRECT_MULTI_EYE
            and len(set(item.get("sources") or [])) >= 2
            and float(item.get("raw_confidence") or 0) >= 0.45
            and float(item.get("detector_score") or 0) >= 0.75
        )
        if frame != proposed_strict + len(track) or not strong_direct:
            break
        track.append(item)
    if not (
        (
            qualification.get("status") == "AVAILABLE"
            or qualification.get("reason") == "insufficient_direct_early_flight_observations"
        )
        and isinstance(proposed_strict, int)
        and isinstance(last_contact, int)
        and contact_state.get("contact_state") == "LIKELY_CONTACT"
        and float(contact_state.get("wrist_ball_distance_diameters") or 100) <= 1.50
        and len(local_poses) >= 3
        and None not in shooter_ids
        and len(shooter_ids) == 1
        and all(
            item.get("person_count") == 1
            and not item.get("identity_break")
            and float(item.get("shooter_selection_confidence") or 0) >= 0.80
            for item in local_poses
        )
        and abs(proposed_strict - pose_frame) <= 2
        and len(track) >= 3
        and [int(item["frame_index"]) for item in track]
            == list(range(proposed_strict, proposed_strict + len(track)))
        and float(track[-1]["center_y_px"])
            <= float(track[-1].get("apparent_short_side_px") or 0)
        and all(
            float(track[index + 1]["center_y_px"]) < float(track[index]["center_y_px"])
            for index in range(len(track) - 1)
        )
    ):
        return []
    return track


def retry_opposite_arm_after_action_withhold(
    identity: dict, release: dict, pose_frames: list[dict], qualification: dict,
) -> tuple[dict, dict, dict | None]:
    """Try the already-supported opposite arm after an early non-shot event."""
    if qualification.get("reason") != "release_candidate_has_no_upward_shot_flight":
        return release, qualification, None
    pose = release.get("pose") or {}
    preferred_side = pose.get("pose_preferred_shooting_side")
    pose_frame = pose.get("pose_preferred_release_frame")
    if preferred_side not in {"left", "right"} or not isinstance(pose_frame, int):
        return release, qualification, None
    opposite_side = "right" if preferred_side == "left" else "left"
    attempt = _decode_release_attempt(
        pose_frames, identity, opposite_side, "pose",
        max(0, pose_frame - 18), pose_frame + 20,
    )
    if not attempt.get("valid_epoch"):
        return release, qualification, None
    proposed = copy.deepcopy(release)
    human_ball = proposed.setdefault("human_ball_release", {})
    human_ball["contact_state_sequence"] = attempt["states"]
    human_ball.setdefault("release_search", {})["selected_side"] = opposite_side
    proposed, _ = frozen_release_for_identity(identity, proposed)
    proposed_qualification = tf_gate(identity, proposed)
    proposed_strict = (proposed.get("summary") or {}).get("strict_release_frame")
    last_contact = attempt.get("last_contact")
    track = direct_top_exit_track(
        identity, proposed, pose_frames, pose_frame, attempt, proposed_qualification,
    )
    direct_top_exit = bool(track)
    action_qualification = shot_action_gate(
        identity, proposed, pose_frames,
        {"status": "AVAILABLE", "reason": "opposite_arm_direct_top_exit_candidate"}
        if direct_top_exit else proposed_qualification,
    )
    if (
        direct_top_exit
        and action_qualification.get("reason") == "release_candidate_has_no_upward_shot_flight"
        and float(action_qualification.get("upward_flight_diameters") or 0) > 0
    ):
        proposed_qualification = {
            "status": "AVAILABLE",
            "reason": "opposite_arm_direct_top_exit_candidate",
            "direct_count": len(track),
            "release_epoch_frames": [last_contact, proposed_strict],
        }
    else:
        proposed_qualification = action_qualification
    if proposed_qualification.get("status") != "AVAILABLE":
        return release, qualification, None
    if direct_top_exit:
        proposed_summary = proposed.setdefault("summary", {})
        proposed_summary.update({
            "trusted_flight_status": "AVAILABLE_SHORT_TOP_EXIT",
            "trusted_flight_frames": [proposed_strict + 1, int(track[-1]["frame_index"])],
            "trusted_flight_point_count": len(track) - 1,
        })
    return proposed, proposed_qualification, {
        "status": "OPPOSITE_ARM_ACTION_RETRY",
        "rejected_release_frame": (release.get("summary") or {}).get("strict_release_frame"),
        "selected_side": opposite_side,
        "release_frame": (proposed.get("summary") or {}).get("strict_release_frame"),
    }


def retry_pose_release_candidates_after_action_withhold(
    identity: dict,
    release: dict,
    pose_frames: list[dict],
    qualification: dict,
    candidates: list[dict],
) -> tuple[dict, dict, dict | None]:
    """Continue to later, independently supported pose events after rejection."""
    if qualification.get("status") != "WITHHELD" or qualification.get("reason") not in {
        "release_candidate_below_knees_consistent_with_dribble",
        "release_candidate_has_no_upward_shot_flight",
        "shot_action_evidence_insufficient_ball_track",
        "shot_action_evidence_insufficient_pose",
        "shot_action_low_release_evidence_inconclusive",
        "release_candidate_below_shoulders_outside_ordinary_shot_scope",
        "missing_strict_release",
    }:
        return release, qualification, None
    pose = release.get("pose") or {}
    current_frame = pose.get("pose_preferred_release_frame")
    current_side = pose.get("pose_preferred_shooting_side")
    rejected = []
    for candidate in candidates:
        frame = candidate.get("frame_index")
        side = candidate.get("shooting_side")
        if not isinstance(frame, int) or side not in {"left", "right"}:
            continue
        if frame == current_frame and side == current_side:
            continue
        attempt = _decode_release_attempt(
            pose_frames,
            identity,
            side,
            "pose",
            max(0, frame - 18),
            frame + 20,
        )
        if not attempt.get("valid_epoch"):
            rejected.append({"pose_frame": frame, "shooting_side": side, "reason": "decoder_abstained"})
            continue
        proposed = copy.deepcopy(release)
        proposed_pose = proposed.setdefault("pose", {})
        proposed_pose["pose_preferred_release_frame"] = frame
        proposed_pose["pose_preferred_shooting_side"] = side
        human_ball = proposed.setdefault("human_ball_release", {})
        human_ball["contact_state_sequence"] = attempt["states"]
        human_ball.setdefault("release_search", {})["selected_side"] = side
        human_ball.setdefault("release_pose", {})["pose_only_frame"] = frame
        proposed, _ = frozen_release_for_identity(identity, proposed)
        tf_qualification = tf_gate(identity, proposed)
        top_exit = direct_top_exit_track(
            identity, proposed, pose_frames, frame, attempt, tf_qualification,
        )
        proposed_qualification = shot_action_gate(
            identity,
            proposed,
            pose_frames,
            {
                "status": "AVAILABLE",
                "reason": "pose_event_direct_top_exit_candidate",
            } if top_exit else tf_qualification,
        )
        if (
            top_exit
            and proposed_qualification.get("reason") == "release_candidate_has_no_upward_shot_flight"
            and float(proposed_qualification.get("upward_flight_diameters") or 0) > 0
        ):
            proposed_qualification = {
                "status": "AVAILABLE",
                "reason": "pose_event_direct_top_exit_candidate",
                "direct_count": len(top_exit),
                "release_epoch_frames": [
                    attempt.get("last_contact"),
                    (proposed.get("summary") or {}).get("strict_release_frame"),
                ],
            }
        if proposed_qualification.get("status") == "AVAILABLE":
            if top_exit:
                strict = int((proposed.get("summary") or {})["strict_release_frame"])
                proposed.setdefault("summary", {}).update({
                    "trusted_flight_status": "AVAILABLE_SHORT_TOP_EXIT",
                    "trusted_flight_frames": [strict + 1, int(top_exit[-1]["frame_index"])],
                    "trusted_flight_point_count": len(top_exit) - 1,
                })
            return proposed, proposed_qualification, {
                "status": "POSE_EVENT_ACTION_RETRY",
                "selected_pose_frame": frame,
                "selected_side": side,
                "release_frame": (proposed.get("summary") or {}).get("strict_release_frame"),
                "rejected_candidates": rejected,
            }
        rejected.append({
            "pose_frame": frame,
            "shooting_side": side,
            "reason": proposed_qualification.get("reason"),
        })
    return release, qualification, None


def withhold_identity_dependent_release(release: dict, qualification: dict) -> dict:
    if qualification.get("status") != "WITHHELD" or qualification.get("reason") not in {
        "static_or_background_track_has_no_sufficient_direct_ball_evidence",
        "direct_flight_has_repeated_abrupt_direction_reversals",
        "release_candidate_below_knees_consistent_with_dribble",
        "release_candidate_has_no_upward_shot_flight",
        "shot_action_evidence_insufficient_ball_track",
        "shot_action_evidence_insufficient_pose",
        "shot_action_low_release_evidence_inconclusive",
        "release_candidate_below_shoulders_outside_ordinary_shot_scope",
    }:
        return release
    withheld = copy.deepcopy(release)
    withheld.setdefault("summary", {}).update({
        "strict_release_frame": None,
        "strict_release_status": "WITHHELD",
        "release_epoch_frames": [None, None],
        "release_epoch_status": "WITHHELD",
        "trusted_flight_frames": [None, None],
        "trusted_flight_status": "WITHHELD",
        "trusted_flight_point_count": 0,
    })
    return withheld


def preserve_available_identity_baseline(
    baseline_identity: dict, baseline_release: dict, identity: dict, release: dict, qualification: dict,
) -> tuple[dict, dict, dict, dict | None]:
    baseline_qualification = tf_gate(baseline_identity, baseline_release)
    baseline_summary = baseline_release.get("summary") or {}
    proposed_summary = release.get("summary") or {}
    baseline_trusted = baseline_summary.get("trusted_flight_frames") or []
    proposed_trusted = proposed_summary.get("trusted_flight_frames") or []
    baseline_direct_frames = {
        int(item["frame_index"])
        for item in baseline_identity.get("track") or []
        if str(item.get("observation_type") or "").startswith("OBSERVED")
    }
    baseline_has_continuous_trusted_flight = (
        len(baseline_trusted) == 2
        and all(isinstance(frame, int) for frame in baseline_trusted)
        and all(
            frame in baseline_direct_frames
            for frame in range(int(baseline_trusted[0]), int(baseline_trusted[1]) + 1)
        )
    )
    matching_epoch_with_stronger_baseline = (
        baseline_summary.get("release_epoch_frames") == proposed_summary.get("release_epoch_frames")
        and baseline_has_continuous_trusted_flight
        and not (len(proposed_trusted) == 2 and all(isinstance(frame, int) for frame in proposed_trusted))
    )
    if baseline_qualification.get("status") == "AVAILABLE" and (
        qualification.get("status") != "AVAILABLE" or matching_epoch_with_stronger_baseline
    ):
        return baseline_identity, baseline_release, baseline_qualification, {
            "status": (
                "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2"
                if matching_epoch_with_stronger_baseline
                else "V3_IDENTITY_PROPOSAL_REJECTED_PRESERVED_AVAILABLE_A2"
            ),
            "proposed_reason": qualification.get("reason"),
        }
    return identity, release, qualification, None


def dual_wrist_release_fallback(
    identity: dict, release: dict, pose_frames: list[dict]
) -> tuple[dict, dict | None]:
    """Repair a late pose release when either wrist directly supports ball contact."""
    summary = release.get("summary") or {}
    strict = summary.get("strict_release_frame")
    if strict is None:
        return release, None
    track = {int(item["frame_index"]): item for item in identity.get("track") or []}
    poses = {int(item["frame_index"]): item.get("pose") or {} for item in pose_frames}
    relations = []
    for frame in range(max(min(track, default=0), int(strict) - 15), int(strict) + 4):
        ball, pose = track.get(frame), poses.get(frame)
        if not ball or not pose or not str(ball.get("observation_type") or "").startswith("OBSERVED"):
            continue
        xy = pose.get("keypoints") or []
        confidence = pose.get("temporal_reliability") or pose.get("confidence") or []
        wrists = [
            tuple(map(float, xy[index][:2]))
            for index in (9, 10)
            if index < len(xy) and index < len(confidence) and float(confidence[index]) >= 0.30
        ]
        if not wrists:
            continue
        size = max(float(ball.get("apparent_short_side_px") or 0), 1.0)
        distance = min(
            math.hypot(float(ball["center_x_px"]) - wrist[0], float(ball["center_y_px"]) - wrist[1])
            for wrist in wrists
        ) / size
        relations.append((frame, distance))
    near = [frame for frame, distance in relations if distance <= 1.0]
    if not near:
        return release, None
    last_contact = max(near)
    separated = [(frame, distance) for frame, distance in relations if frame > last_contact and distance >= 2.0]
    if len(separated) < 3 or separated[:3][-1][0] - separated[0][0] > 4:
        return release, None
    proposed = last_contact + 1
    if proposed >= int(strict) or any(frame not in track for frame in range(proposed, proposed + 4)):
        return release, None
    adjusted = copy.deepcopy(release)
    adjusted_summary = adjusted.setdefault("summary", {})
    adjusted_summary["last_likely_contact_frame"] = last_contact
    adjusted_summary["strict_release_frame"] = proposed
    adjusted_summary["release_epoch_frames"] = [last_contact, proposed]
    adjusted_summary["trusted_flight_frames"] = [proposed + 1, min(proposed + 16, max(track))]
    return adjusted, {
        "status": "DUAL_WRIST_RELEASE_FALLBACK",
        "original_release_frame": int(strict),
        "last_contact_frame": last_contact,
        "release_frame": proposed,
        "first_separated_pose_frame": separated[0][0],
        "minimum_separated_distance_diameters": round(min(distance for _, distance in separated[:3]), 4),
    }


def run(
    video: Path, output: Path, source_sha256: str | None = None,
    pose_release_hint: int | None = None, product_release_pose: dict | None = None,
    resume_first_pass: bool = False,
    product_pose_context_path: Path | None = None,
) -> dict:
    detector_device, tracker_device = inference_devices()
    benchmark = output / "benchmark"
    predictions = output / "a2"
    manifest_path = benchmark / "canonical_manifest.json"
    existing_manifest = load(manifest_path) if resume_first_pass and manifest_path.is_file() else {}
    reuse_benchmark = bool(
        video.is_file() and source_sha256
        and existing_manifest.get("benchmark_id") == "P_EYE_PRODUCT_UPLOAD"
        and existing_manifest.get("source_video_sha256") == source_sha256.lower()
    )
    if not reuse_benchmark:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prepare_p_eye_benchmark.py"),
             "--benchmark", str(benchmark), "--source-video", str(video),
             "--benchmark-id", "P_EYE_PRODUCT_UPLOAD",
             *(["--source-sha256", source_sha256] if source_sha256 else [])],
            cwd=ROOT, check=True,
        )
    pose_sidecar = output / "P_EYE_PRODUCT_POSE.json"
    child_env = os.environ.copy()
    child_env["P_EYE_POSE_SIDECAR"] = str(pose_sidecar)
    if product_pose_context_path:
        child_env['P_EYE_PRODUCT_POSE_CONTEXT'] = str(product_pose_context_path.resolve())
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_p_eye_frozen_first_pass.py"),
             "--benchmark", str(benchmark), "--output-dir", str(predictions),
             "--device", detector_device, "--x2-3-a2", "--skip-visualization",
             "--shared-appearance-pass", "--shared-rfdetr-pass", "--stop-after-x2",
             "--product-spatial-grouping",
             *(["--resume"] if resume_first_pass else [])],
            cwd=ROOT, check=True, env=child_env,
        )
    except subprocess.CalledProcessError:
        first_pass_log = predictions / "FIRST_PASS_RUN.log"
        if first_pass_log.is_file():
            raise RuntimeError("P-EYE first pass failed:\n" + first_pass_log.read_text(
                encoding="utf-8", errors="replace"
            )[-1200:]) from None
        raise

    x1 = load(predictions / "FIRST_PASS_X1.json")
    a2_identity = load(predictions / "FIRST_PASS_X2_3_A2_IDENTITY.json")
    a2_release = load(predictions / "FIRST_PASS_X2_X2_2.json")
    pools = full_pool(x1)
    pose_payload = load(pose_sidecar) if pose_sidecar.is_file() else {}
    pose_frames = pose_payload.get("frames") or []
    pose_release_candidates = pose_payload.get("release_candidates") or []
    anchor = automatic_anchor(x1, a2_release, pools)
    if (a2_release.get("summary") or {}).get("trusted_flight_status") != "AVAILABLE":
        launch_anchor = pose_pool_launch_anchor(
            pools, pose_frames, float((a2_release.get("human_ball_release") or {}).get("fps") or 30.0),
        )
        if launch_anchor is not None:
            anchor = launch_anchor
    pose_anchor_used = anchor is None
    if anchor is not None and len(anchor) > 4 and anchor[4] == "pose_pool_launch":
        pose_anchor_used = True
    if anchor is None:
        anchor = pose_sidecar_anchor(a2_release, pools, pose_frames, pose_release_hint)
    product_pose_anchor_used = False
    if anchor is None:
        a2_strict = (a2_release.get("summary") or {}).get("strict_release_frame")
        alternate_hint = a2_strict if (
            isinstance(a2_strict, int)
            and isinstance(pose_release_hint, int)
            and abs(a2_strict - pose_release_hint) <= 3
        ) else None
        anchor = product_release_pose_anchor(
            pools,
            pose_release_hint,
            product_release_pose,
            float((a2_release.get("human_ball_release") or {}).get("fps") or 30.0),
            alternate_hint,
        )
        product_pose_anchor_used = anchor is not None
    if anchor is None and (a2_release.get("summary") or {}).get("strict_release_frame") is None:
        anchor = pose_pool_launch_anchor(
            pools,
            pose_frames,
            float((a2_release.get("human_ball_release") or {}).get("fps") or 30.0),
        )
        pose_anchor_used = anchor is not None
    reverse_anchor_used = False
    if anchor is None:
        anchor = late_strong_flight_anchor(a2_release, pools)
        reverse_anchor_used = anchor is not None
    identity, release, detail, trace = a2_identity, a2_release, [], {}
    status = "PRESERVED_A2_NO_STRONG_DIRECT_ANCHOR"
    anchor_record = None
    release_fallback = None
    reverse_qualification = None

    if reverse_anchor_used:
        if not TAP_SOURCE.is_dir() or not CHECKPOINT.is_file():
            raise FileNotFoundError("TAPNext++ source or 256x256 checkpoint is missing")
        sys.path.insert(0, str(TAP_SOURCE))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP

        model = TAPNextPP.from_checkpoint(CHECKPOINT, device=tracker_device, input_resolution=256)
        reverse_trace = track_from_anchor_reverse(
            model, benchmark / "frames", anchor, max(0, int(anchor[0]) - round(1.5 * anchor[3]))
        )
        bridge = reverse_correspondence_bridge(
            a2_release, pools, pose_frames, anchor, reverse_trace,
        )
        if bridge is None:
            anchor = None
        else:
            identity, release, reverse_qualification, detail = bridge
            trace = track_from_anchor(model, benchmark / "frames", anchor, max(pools))
            identity, suffix_detail = extend_strong_direct_suffix(identity, pools, trace)
            identity, x1_suffix_detail = extend_motion_consistent_x1_suffix(identity, x1)
            detail += suffix_detail + x1_suffix_detail
            status = "V3_APPLIED"
            release_fallback = {
                "status": "LATE_STRONG_BALL_REVERSE_CORRESPONDENCE",
                "release_frame": release["summary"]["strict_release_frame"],
                "anchor_frame": int(anchor[0]),
            }
            anchor_record = {
                "frame": int(anchor[0]),
                "candidate_id": anchor[1].observation_id,
                "xy": [float(anchor[1].center_x), float(anchor[1].center_y)],
                "source": anchor[4],
            }

    if anchor is not None and not reverse_anchor_used:
        if not TAP_SOURCE.is_dir() or not CHECKPOINT.is_file():
            raise FileNotFoundError("TAPNext++ source or 256x256 checkpoint is missing")
        sys.path.insert(0, str(TAP_SOURCE))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP

        end = max(pools)
        model = TAPNextPP.from_checkpoint(CHECKPOINT, device=tracker_device, input_resolution=256)
        trace = track_from_anchor(model, benchmark / "frames", anchor, end)
        config = StateAwareFusionConfig()
        identity_pools = {
            frame: [item for item in candidates
                    if len(item.sources) >= config.override_support_min_sources
                    and item.raw_confidence >= config.override_support_raw_confidence]
            if frame < anchor[0] else candidates
            for frame, candidates in pools.items()
        }
        identity, detail = build_identity(x1, a2_release, identity_pools, anchor, trace)
        temporal_launch_used = len(anchor) > 4 and anchor[4] == "pose_sidecar_temporal_launch"
        first_ambiguous = min((
            int(item["frame"]) for item in detail
            if temporal_launch_used and item.get("status") == "AMBIGUOUS_TRACKER_GAP"
        ), default=None)
        identity, prefix_detail = extend_direct_hand_prefix(identity, a2_release, pools, pose_frames)
        identity, suffix_detail = extend_strong_direct_suffix(identity, pools, trace)
        identity, x1_suffix_detail = extend_motion_consistent_x1_suffix(identity, x1)
        detail = prefix_detail + detail + suffix_detail + x1_suffix_detail
        if first_ambiguous is not None:
            identity["track"] = [
                item for item in identity.get("track") or []
                if int(item["frame_index"]) < first_ambiguous
            ]
            detail.append({
                "frame": first_ambiguous,
                "status": "TEMPORAL_LAUNCH_STOPPED_AT_FIRST_AMBIGUOUS_TRACKER_FRAME",
            })
        try:
            launch_bridge_used = product_pose_anchor_used or (
                len(anchor) > 4 and anchor[4] in {"pose_gap_launch", "pose_pool_launch"}
            )
            if launch_bridge_used:
                event = int(anchor[2])
                pose_pool_attempt = pose_pool_release_epoch(
                    pose_frames, identity, int(anchor[0]), release_hint=event,
                ) if len(anchor) > 4 and anchor[4] == "pose_pool_launch" else None
                if len(anchor) > 4 and anchor[4] == "pose_pool_launch":
                    if pose_pool_attempt is None:
                        raise ValueError("pose-pool launch has no decoded hand-ball release epoch")
                    strict_event = int(pose_pool_attempt["strict_frame"])
                    contact_event = int(pose_pool_attempt["last_contact"])
                else:
                    strict_event = event
                    contact_event = event - 1
                direct_frames = sorted(
                    int(item["frame_index"])
                    for item in identity.get("track") or []
                    if str(item.get("observation_type") or "").startswith("OBSERVED")
                    and int(item["frame_index"]) > strict_event
                )
                if len(direct_frames) < 3:
                    raise ValueError("product release pose has insufficient direct flight")
                release = copy.deepcopy(a2_release)
                if pose_pool_attempt is not None:
                    human_ball = release.setdefault("human_ball_release", {})
                    human_ball["contact_state_sequence"] = pose_pool_attempt["states"]
                    human_ball.setdefault("release_search", {})["selected_side"] = (
                        pose_pool_attempt["shooting_side"]
                    )
                summary = release.setdefault("summary", {})
                summary.update({
                    "last_likely_contact_frame": contact_event,
                    "strict_release_frame": strict_event,
                    "release_epoch_frames": [contact_event, strict_event],
                    "trusted_flight_frames": [strict_event + 1, min(strict_event + 16, direct_frames[-1])],
                    "trusted_flight_status": "AVAILABLE",
                })
                release_fallback = {
                    "status": (
                        "POSE_POOL_BALL_FLIGHT_BRIDGE"
                        if len(anchor) > 4 and anchor[4] == "pose_pool_launch"
                        else "POSE_GAP_BALL_FLIGHT_BRIDGE" if not product_pose_anchor_used
                        else "PRODUCT_RELEASE_POSE_BALL_FLIGHT_BRIDGE"
                    ),
                    "release_frame": strict_event,
                    "anchor_frame": anchor[0],
                    "direct_post_release_frames": len(direct_frames),
                }
            else:
                release, _ = frozen_release_for_identity(identity, a2_release)
                release, product_epoch_bridge = product_release_pose_epoch_bridge(
                    identity, release, pose_release_hint, product_release_pose,
                )
                if product_epoch_bridge is not None:
                    release_fallback = product_epoch_bridge
            if (
                pose_anchor_used
                and not product_pose_anchor_used
                and release["summary"].get("strict_release_frame") is None
            ):
                side = (a2_release.get("human_ball_release") or {}).get("release_pose", {}).get("shooting_side")
                event = int(anchor[2])
                attempt = _decode_release_attempt(
                    pose_frames, identity, side, "pose", max(0, event - 18), event + 20,
                )
                if (
                    attempt["valid_epoch"]
                    and abs(int(attempt["strict_frame"]) - event) <= 9
                    and attempt["contact_coverage"] >= 0.60
                ):
                    bridged = copy.deepcopy(a2_release)
                    bridged["human_ball_release"]["contact_state_sequence"] = attempt["states"]
                    release, _ = frozen_release_for_identity(identity, bridged)
                    release_fallback = {
                        "status": "POSE_SIDECAR_CONTACT_BRIDGE",
                        "release_frame": release["summary"].get("strict_release_frame"),
                        "anchor_frame": anchor[0],
                    }
            status = "V3_APPLIED"
        except (KeyError, TypeError, ValueError):
            release = a2_release
            status = "V3_DECODER_WITHHELD"
        anchor_record = {
            "frame": int(anchor[0]),
            "candidate_id": anchor[1].observation_id,
            "xy": [float(anchor[1].center_x), float(anchor[1].center_y)],
            "source": (
                anchor[4] if len(anchor) > 4
                else "pose_sidecar_single_frame_strong"
                    if anchor[1].raw_confidence >= 0.50 and anchor[1].detector_score >= 0.75
                    else "pose_sidecar_temporal_direct_sequence"
            ) if pose_anchor_used else "automatic_single_frame_strong",
        }

    gate = reverse_qualification or tf_gate(identity, release)
    identity, release, gate, baseline_preservation = preserve_available_identity_baseline(
        a2_identity, a2_release, identity, release, gate,
    )
    if baseline_preservation is not None:
        detail.append(baseline_preservation)
        status = baseline_preservation["status"]
    release, pose_interval_union = reconcile_release_pose_interval(identity, release, pose_frames, gate)
    if pose_interval_union is not None:
        detail.append(pose_interval_union)
        gate = tf_gate(identity, release)
    if anchor is None and gate.get("reason") == "static_or_background_track_has_no_sufficient_direct_ball_evidence":
        adjusted_release, release_fallback = dual_wrist_release_fallback(identity, release, pose_frames)
        adjusted_gate = tf_gate(identity, adjusted_release)
        if adjusted_gate.get("status") == "AVAILABLE":
            release = adjusted_release
            gate = adjusted_gate
            status = "V3_DUAL_WRIST_RELEASE_FALLBACK"
        else:
            release_fallback = None
    gate = shot_action_gate(identity, release, pose_frames, gate)
    release, gate, action_retry = retry_opposite_arm_after_action_withhold(
        identity, release, pose_frames, gate,
    )
    if action_retry is not None:
        release_fallback = action_retry
        detail.append(action_retry)
        status = "V3_OPPOSITE_ARM_ACTION_RETRY"
    release, gate, event_retry = retry_pose_release_candidates_after_action_withhold(
        identity, release, pose_frames, gate, pose_release_candidates,
    )
    if event_retry is not None:
        release_fallback = event_retry
        detail.append(event_retry)
        status = "V3_POSE_EVENT_ACTION_RETRY"
    if gate.get("status") == "WITHHELD" and gate.get("reason") in {
        "release_candidate_below_knees_consistent_with_dribble",
        "release_candidate_has_no_upward_shot_flight",
        "shot_action_evidence_insufficient_ball_track",
        "shot_action_evidence_insufficient_pose",
        "shot_action_low_release_evidence_inconclusive",
        "release_candidate_below_shoulders_outside_ordinary_shot_scope",
    }:
        status = "V3_SHOT_ACTION_WITHHELD"
    summary = release.get("summary") or {}
    trusted_bounds = summary.get("trusted_flight_frames") or []
    if (
        gate.get("status") == "AVAILABLE"
        and isinstance(summary.get("strict_release_frame"), int)
        and len(trusted_bounds) == 2
        and all(isinstance(frame, int) for frame in trusted_bounds)
    ):
        cut_frame = first_hard_scene_cut(
            benchmark / "frames", int(summary["strict_release_frame"]), int(trusted_bounds[1])
        )
        if cut_frame is not None:
            gate = {
                "status": "WITHHELD",
                "reason": "hard_scene_cut_intersects_trusted_flight",
                "scene_cut_frame": cut_frame,
            }
            detail.append({"frame": cut_frame, "status": "TRUSTED_FLIGHT_STOPPED_AT_HARD_SCENE_CUT"})
            status = "V3_TRUSTED_FLIGHT_WITHHELD_AT_SCENE_CUT"
    if gate.get("reason") in {
        "direct_flight_has_repeated_abrupt_direction_reversals",
        "hard_scene_cut_intersects_trusted_flight",
    }:
        release = copy.deepcopy(release)
        release.setdefault("summary", {}).update({
            "trusted_flight_frames": [None, None],
            "trusted_flight_status": "WITHHELD",
            "trusted_flight_point_count": 0,
        })
        if gate["reason"] == "direct_flight_has_repeated_abrupt_direction_reversals":
            status = "V3_IDENTITY_CONTINUITY_WITHHELD"
    release = withhold_identity_dependent_release(release, gate)
    supported_display_track, supported_display_detail = recover_supported_display_track(
        identity, pools, gate, release
    )
    summary = release.get("summary") or {}
    payload = {
        "schema_version": "P_EYE_PRODUCT_FULL_LIFECYCLE_RESULT_V1",
        "runner_revision": "pose-multitrack-event-retry-v30-launch-contact-search",
        "method": METHOD,
        "status": status,
        "production_eligible": False,
        "qualification": gate,
        "anchor": anchor_record,
        "strict_release_frame": summary.get("strict_release_frame"),
        "release_epoch_frames": summary.get("release_epoch_frames"),
        "trusted_flight_frames": summary.get("trusted_flight_frames"),
        "track": identity.get("track") or [],
        "supported_display_track": supported_display_track,
        "pose_track": pose_frames,
        "selection_detail": detail + supported_display_detail,
        "release_fallback": release_fallback,
        "tracker_runtime_device": tracker_device if anchor is not None else None,
        "tracker_trace_frame_count": len(trace),
    }
    save(output / "P_EYE_PRODUCT_V3_RESULT.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-sha256", default=None)
    parser.add_argument("--pose-release-hint", type=int)
    parser.add_argument("--product-release-pose", type=Path)
    parser.add_argument("--product-pose-context", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume a matching saved first pass.")
    args = parser.parse_args()
    product_release_pose = load(args.product_release_pose) if args.product_release_pose else None
    result = run(
        args.video.resolve(), args.output_dir.resolve(), args.source_sha256,
        args.pose_release_hint, product_release_pose, args.resume, args.product_pose_context,
    )
    print(json.dumps({key: result.get(key) for key in ("method", "status", "qualification", "strict_release_frame")}, ensure_ascii=False))
    state_path = args.output_dir.resolve() / "a2" / "FIRST_PASS_RUN_STATE.json"
    if state_path.is_file():
        state = load(state_path)
        step_seconds = {
            name: detail["duration_seconds"]
            for name, detail in (state.get("steps") or {}).items()
            if detail.get("duration_seconds") is not None
        }
        print(json.dumps({"first_pass_step_seconds": step_seconds}, ensure_ascii=False))


if __name__ == "__main__":
    main()
