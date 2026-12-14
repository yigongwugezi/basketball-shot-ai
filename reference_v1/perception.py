from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def pose_candidates(result: Any) -> list[dict[str, Any]]:
    """Normalize every YOLO person pose candidate in original-frame pixels."""
    if result.boxes is None or result.keypoints is None or not len(result.boxes):
        return []
    boxes = np.asarray(result.boxes.xyxy.cpu().tolist(), dtype=float)
    keypoints = np.asarray(result.keypoints.xy.cpu().tolist(), dtype=float)
    confidence = (
        np.asarray(result.keypoints.conf.cpu().tolist(), dtype=float)
        if result.keypoints.conf is not None
        else np.ones(keypoints.shape[:2], dtype=float)
    )
    return [
        {
            "bbox": box.tolist(),
            "keypoints": points.tolist(),
            "confidence": scores.tolist(),
            "visible_keypoints": int(np.sum(scores >= 0.25)),
            "person_count": int(len(boxes)),
        }
        for box, points, scores in zip(boxes, keypoints, confidence)
    ]


def release_pose_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick a clearly raised shooting-arm pose at the release anchor, if one exists."""
    ranked = []
    for candidate in candidates:
        points = candidate.get("keypoints") or []
        confidence = candidate.get("confidence") or []
        if len(points) <= 10 or len(confidence) <= 10:
            continue
        shoulders = [
            float(points[index][1]) for index in (5, 6)
            if float(confidence[index]) >= 0.30
        ]
        wrists = [
            (float(points[index][1]), float(confidence[index])) for index in (9, 10)
            if float(confidence[index]) >= 0.40
        ]
        if not shoulders or not wrists:
            continue
        body_height = max(float(candidate["bbox"][3]) - float(candidate["bbox"][1]), 1.0)
        raised = max((sum(shoulders) / len(shoulders) - y) / body_height for y, _ in wrists)
        ranked.append((raised, candidate))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    if ranked[0][0] < 0.05 or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.10):
        return None
    return ranked[0][1]


@dataclass
class ShooterSelection:
    candidate: dict[str, Any] | None
    track_id: int | None
    confidence: float
    identity_break: bool
    crop_status: str
    ambiguous: bool


class ShooterContinuitySelector:
    """Small deterministic selector for the trimmed, single-shooter V1 contract."""

    def __init__(self, max_gap: int = 5) -> None:
        self.max_gap = max_gap
        self.previous: dict[str, Any] | None = None
        self.last_supported: dict[str, Any] | None = None
        self.missing = 0
        self.track_id = 0
        self.had_track = False
        self.previous_candidate_count = 0

    def select(
        self,
        candidates: list[dict[str, Any]],
        focus_point: tuple[float, float] | None = None,
    ) -> ShooterSelection:
        if not candidates:
            self.missing += 1
            self.previous_candidate_count = 0
            if self.missing > self.max_gap:
                self.previous = None
            return ShooterSelection(
                None,
                self.track_id if self.had_track else None,
                0.0,
                False,
                "missing_person",
                False,
            )

        if self.previous is None:
            candidate, ambiguous = (
                self._reacquire(candidates)
                if self.had_track and self.last_supported is not None
                else self._initial(candidates, focus_point)
            )
            identity_break = self.had_track
            if not self.had_track or identity_break:
                self.track_id += 1
            self.had_track = True
            self.previous = candidate
            self.last_supported = candidate
            self.missing = 0
            self.previous_candidate_count = len(candidates)
            return ShooterSelection(
                candidate,
                self.track_id,
                self._initial_confidence(candidate, candidates),
                identity_break,
                "reacquired" if identity_break else "ok",
                ambiguous,
            )

        ranked = sorted(
            ((self._continuity_score(candidate, focus_point), candidate) for candidate in candidates),
            key=lambda item: item[0],
            reverse=True,
        )
        score, candidate = ranked[0]
        ambiguous = len(ranked) > 1 and score - ranked[1][0] < 0.08
        plausible_split = [
            item for item in candidates if _iou(self.previous["bbox"], item["bbox"]) >= 0.45
        ]
        if (
            self.previous_candidate_count == 1
            and len(plausible_split) > 1
            and any(
                _iou(left["bbox"], right["bbox"]) < 0.50
                for index, left in enumerate(plausible_split)
                for right in plausible_split[index + 1 :]
            )
        ):
            self.previous = None
            self.missing += 1
            self.previous_candidate_count = len(candidates)
            return ShooterSelection(
                None,
                self.track_id,
                0.0,
                False,
                "ambiguous_identity_split",
                True,
            )
        if score < 0.35:
            self.missing += 1
            self.previous_candidate_count = len(candidates)
            if self.missing <= self.max_gap:
                return ShooterSelection(
                    None,
                    self.track_id,
                    round(score, 4),
                    False,
                    "unsupported_continuity_gap",
                    ambiguous,
                )
            candidate, area_ambiguous = self._initial(candidates, focus_point)
            self.track_id += 1
            self.previous = candidate
            self.last_supported = candidate
            self.missing = 0
            self.previous_candidate_count = len(candidates)
            return ShooterSelection(
                candidate,
                self.track_id,
                self._initial_confidence(candidate, candidates),
                True,
                "reacquired",
                ambiguous or area_ambiguous,
            )

        self.previous = candidate
        self.last_supported = candidate
        self.missing = 0
        self.previous_candidate_count = len(candidates)
        return ShooterSelection(
            candidate,
            self.track_id,
            round(score, 4),
            False,
            "ambiguous" if ambiguous else "ok",
            ambiguous,
        )

    @staticmethod
    def _largest(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        ordered = sorted(candidates, key=lambda item: _area(item["bbox"]), reverse=True)
        largest = _area(ordered[0]["bbox"])
        ratio = _area(ordered[1]["bbox"]) / largest if len(ordered) > 1 and largest > 0 else 0.0
        return ordered[0], ratio >= 0.65

    def _initial(
        self,
        candidates: list[dict[str, Any]],
        focus_point: tuple[float, float] | None,
    ) -> tuple[dict[str, Any], bool]:
        # The X1 ball path is not identity-qualified yet. Use it only as a
        # continuity tie-break after the principal player has been established.
        return self._largest(candidates)

    def _reacquire(
        self, candidates: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], bool]:
        assert self.last_supported is not None
        saved = self.previous
        self.previous = self.last_supported
        ranked = sorted(
            ((self._continuity_score(candidate), candidate) for candidate in candidates),
            key=lambda item: item[0],
            reverse=True,
        )
        self.previous = saved
        if ranked[0][0] < 0.20:
            return self._largest(candidates)
        ambiguous = len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08
        return ranked[0][1], ambiguous

    @staticmethod
    def _initial_confidence(candidate: dict[str, Any], candidates: list[dict[str, Any]]) -> float:
        visible = candidate["visible_keypoints"] / 17
        largest = max(_area(item["bbox"]) for item in candidates)
        dominance = _area(candidate["bbox"]) / largest if largest > 0 else 0.0
        return round(min(1.0, 0.55 * visible + 0.45 * dominance), 4)

    def _continuity_score(
        self,
        candidate: dict[str, Any],
        focus_point: tuple[float, float] | None = None,
    ) -> float:
        assert self.previous is not None
        continuity = _continuity_score_between(self.previous, candidate)
        # A directly observed ball can break ties near the shooter, especially
        # on the first frame after a gap. It cannot override poor continuity.
        return continuity + 0.12 * _focus_score(candidate, focus_point)


def _focus_score(
    candidate: dict[str, Any], focus_point: tuple[float, float] | None
) -> float:
    """Return local ball/person support without attracting to a ball in flight."""
    if focus_point is None:
        return 0.0
    box = candidate["bbox"]
    scale = max(math.sqrt(_area(box)), 1.0)
    x, y = focus_point
    dx = max(float(box[0]) - x, 0.0, x - float(box[2]))
    dy = max(float(box[1]) - y, 0.0, y - float(box[3]))
    outside = math.hypot(dx, dy) / scale
    if outside > 0.45:
        return 0.0
    confidence = np.asarray(candidate["confidence"], dtype=float)
    points = np.asarray(candidate["keypoints"], dtype=float)
    wrists = [index for index in (9, 10) if confidence[index] >= 0.25]
    wrist_distance = min(
        (math.dist((float(points[index][0]), float(points[index][1])), focus_point) / scale for index in wrists),
        default=outside,
    )
    return float(math.exp(-3.0 * min(outside, wrist_distance)))


def select_ball_supported_pose_track(
    candidates_by_frame: dict[int, list[dict[str, Any]]],
    ball_by_frame: dict[int, tuple[float, float, float]],
    *,
    max_tracks: int = 4,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Select one stable person track only after repeated ball-to-hand support."""
    if not any(candidates_by_frame.values()):
        return {}, {
            "status": "WITHHELD",
            "reason": "no_pose_person_candidates",
            "candidate_track_count": 0,
            "support_frame_count": 0,
        }

    tracks: list[dict[str, Any]] = []
    for frame in sorted(candidates_by_frame):
        candidates = candidates_by_frame[frame]
        matches = sorted(
            (
                (_continuity_score_between(track["items"][track["last_frame"]], candidate), track_index, candidate_index)
                for track_index, track in enumerate(tracks)
                if frame - int(track["last_frame"]) <= 5
                for candidate_index, candidate in enumerate(candidates)
            ),
            reverse=True,
        )
        used_tracks: set[int] = set()
        used_candidates: set[int] = set()
        for score, track_index, candidate_index in matches:
            if score < 0.35 or track_index in used_tracks or candidate_index in used_candidates:
                continue
            tracks[track_index]["items"][frame] = candidates[candidate_index]
            tracks[track_index]["last_frame"] = frame
            used_tracks.add(track_index)
            used_candidates.add(candidate_index)
        for candidate_index, candidate in enumerate(candidates):
            if candidate_index not in used_candidates:
                tracks.append({"items": {frame: candidate}, "last_frame": frame})

    stable_tracks = sorted(
        tracks,
        key=lambda track: len(track["items"]),
        reverse=True,
    )[:max_tracks]
    ranked: list[tuple[int, int, float, dict[int, dict[str, Any]]]] = []
    for track in stable_tracks:
        run = 0
        best_run = 0
        supported = 0
        minimum_distance = float("inf")
        previous_frame: int | None = None
        for frame, candidate in sorted(track["items"].items()):
            ball = ball_by_frame.get(frame)
            confidence = candidate.get("confidence") or []
            points = candidate.get("keypoints") or []
            wrists = [
                points[index]
                for index in (9, 10)
                if index < len(points)
                and index < len(confidence)
                and float(confidence[index]) >= 0.30
            ]
            distance = (
                min(math.dist((float(point[0]), float(point[1])), ball[:2]) for point in wrists)
                / max(float(ball[2]), 1.0)
                if ball is not None and wrists and float(ball[2]) > 0
                else float("inf")
            )
            if distance <= 1.75:
                run = run + 1 if previous_frame == frame - 1 else 1
                supported += 1
                minimum_distance = min(minimum_distance, distance)
                best_run = max(best_run, run)
            else:
                run = 0
            previous_frame = frame
        if best_run >= 3:
            ranked.append((best_run, supported, -minimum_distance, track["items"]))

    ranked.sort(key=lambda item: item[:3], reverse=True)
    if not ranked:
        return {}, {
            "status": "WITHHELD",
            "reason": "no_stable_multiframe_ball_hand_association",
            "candidate_track_count": len(stable_tracks),
            "support_frame_count": 0,
        }
    if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2] and abs(ranked[0][2] - ranked[1][2]) < 0.25:
        return {}, {
            "status": "WITHHELD",
            "reason": "ambiguous_multiframe_ball_hand_association",
            "candidate_track_count": len(stable_tracks),
            "support_frame_count": ranked[0][1],
        }
    selected = dict(ranked[0][3])
    last_frame = max(selected)
    for frame in sorted(item for item in candidates_by_frame if item > last_frame):
        if frame - last_frame > 5:
            break
        options = sorted(
            (
                (_continuity_score_between(selected[last_frame], candidate), candidate)
                for candidate in candidates_by_frame[frame]
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        if not options or options[0][0] < 0.35:
            continue
        if len(options) > 1 and options[0][0] - options[1][0] < 0.08:
            continue
        selected[frame] = options[0][1]
        last_frame = frame
    return selected, {
        "status": "AVAILABLE",
        "reason": "stable_multiframe_ball_hand_association",
        "candidate_track_count": len(stable_tracks),
        "support_frame_count": ranked[0][1],
        "maximum_consecutive_support_frames": ranked[0][0],
        "minimum_wrist_ball_distance_diameters": round(-ranked[0][2], 4),
    }


def _continuity_score_between(
    previous: dict[str, Any], candidate: dict[str, Any]
) -> float:
    previous_box = previous["bbox"]
    box = candidate["bbox"]
    scale = max(math.sqrt(_area(previous_box)), 1.0)
    center_distance = math.dist(_center(previous_box), _center(box)) / scale
    area_ratio = max(_area(box), 1.0) / max(_area(previous_box), 1.0)
    scale_similarity = math.exp(-abs(math.log(area_ratio)))
    pose_distance = math.dist(_pose_center(previous), _pose_center(candidate)) / scale
    visible = candidate["visible_keypoints"] / 17
    return float(
        0.45 * _iou(previous_box, box)
        + 0.25 * math.exp(-2.0 * center_distance)
        + 0.15 * scale_similarity
        + 0.10 * math.exp(-2.0 * pose_distance)
        + 0.05 * visible
    )


def _area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _center(box: list[float]) -> tuple[float, float]:
    return (float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2)


def _pose_center(candidate: dict[str, Any]) -> tuple[float, float]:
    points = np.asarray(candidate["keypoints"], dtype=float)
    confidence = np.asarray(candidate["confidence"], dtype=float)
    torso = [index for index in (5, 6, 11, 12) if confidence[index] >= 0.25]
    if torso:
        center = np.mean(points[torso], axis=0)
        return float(center[0]), float(center[1])
    return _center(candidate["bbox"])


def _iou(first: list[float], second: list[float]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _area(first) + _area(second) - intersection
    return intersection / union if union > 0 else 0.0
