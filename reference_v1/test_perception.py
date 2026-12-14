from __future__ import annotations

import copy

import numpy as np

from benchmarks.reference_v1.model_adapters import RtmlibPoseAdapter

from .analysis import joint_angle
from .perception import ShooterContinuitySelector, select_ball_supported_pose_track
from .pipeline import _candidate_pose_fallback, _pose_matches_candidate
from .pose.reliability import build_analysis_pose


def _candidate(box: list[float], offset: float = 0.0) -> dict:
    points = [[box[0] + 10 + offset, box[1] + 10 + index * 4] for index in range(17)]
    return {
        "bbox": box,
        "keypoints": points,
        "confidence": [0.95] * 17,
        "visible_keypoints": 17,
        "person_count": 2,
    }


def test_larger_bystander_does_not_steal_track() -> None:
    selector = ShooterContinuitySelector()
    shooter = _candidate([0, 0, 100, 200])
    first = selector.select([shooter, _candidate([300, 0, 360, 120])])
    assert first.candidate is shooter
    continuing = _candidate([5, 2, 100, 202])
    bystander = _candidate([180, -20, 360, 260])
    second = selector.select([bystander, continuing])
    assert second.candidate is continuing
    assert second.track_id == first.track_id
    assert not second.identity_break


def test_long_gap_requires_reacquisition_and_identity_break() -> None:
    selector = ShooterContinuitySelector(max_gap=2)
    first = selector.select([_candidate([0, 0, 100, 200])])
    assert first.track_id == 1
    for _ in range(3):
        missing = selector.select([])
        assert missing.candidate is None
    reacquired = selector.select([_candidate([250, 0, 350, 200])])
    assert reacquired.identity_break
    assert reacquired.track_id == 2
    assert reacquired.crop_status == "reacquired"


def test_default_selector_waits_for_shooter_after_five_occluded_frames() -> None:
    selector = ShooterContinuitySelector()
    shooter = _candidate([600, 220, 660, 320])
    selector.select([shooter])
    bystander = _candidate([420, 240, 470, 380])
    for _ in range(5):
        missing = selector.select([bystander])
        assert missing.candidate is None
        assert not missing.identity_break
    returned = selector.select([_candidate([605, 215, 665, 325]), bystander])
    assert returned.track_id == 1
    assert not returned.identity_break
    assert returned.candidate["bbox"][0] == 605


def test_partial_exit_does_not_continue_track_on_adjacent_person_detection() -> None:
    selector = ShooterContinuitySelector()
    selector.select([_candidate([0, 343, 94, 699])])

    selected = selector.select([_candidate([18, 223, 147, 478])])

    assert selected.candidate is None
    assert selected.track_id == 1
    assert selected.crop_status == "unsupported_continuity_gap"


def test_split_after_single_overlap_abstains_then_reacquires_with_identity_break() -> None:
    selector = ShooterContinuitySelector()
    selector.select([_candidate([50, 0, 250, 300])])

    split = selector.select([
        _candidate([0, 0, 170, 300]),
        _candidate([110, 0, 280, 300]),
    ])
    reacquired = selector.select([_candidate([115, 0, 285, 300])])

    assert split.candidate is None
    assert split.crop_status == "ambiguous_identity_split"
    assert split.ambiguous
    assert reacquired.identity_break
    assert reacquired.track_id == 2


def test_unqualified_ball_does_not_choose_smaller_player_on_initialization() -> None:
    selector = ShooterContinuitySelector()
    shooter = _candidate([300, 50, 400, 250])
    bystander = _candidate([0, 0, 240, 400])

    selected = selector.select([bystander, shooter], focus_point=(390, 140))

    assert selected.candidate is bystander


def test_ball_in_flight_does_not_pull_identity_away() -> None:
    selector = ShooterContinuitySelector()
    shooter = _candidate([0, 0, 100, 200])
    selector.select([shooter])
    continuing = _candidate([4, 0, 104, 200])
    distant_player = _candidate([300, 0, 430, 240])

    selected = selector.select(
        [distant_player, continuing], focus_point=(420, 30)
    )

    assert selected.candidate is continuing


def test_reacquisition_prefers_last_shooter_over_larger_bystander() -> None:
    selector = ShooterContinuitySelector(max_gap=1)
    selector.select([_candidate([0, 0, 100, 200])])
    selector.select([])
    selector.select([])
    continuing = _candidate([8, 2, 108, 202])
    larger_bystander = _candidate([180, -20, 380, 300])

    selected = selector.select([larger_bystander, continuing])

    assert selected.candidate is continuing
    assert selected.identity_break


def _candidate_with_wrist(box: list[float], wrist: tuple[float, float]) -> dict:
    candidate = _candidate(box)
    candidate["keypoints"][9] = list(wrist)
    candidate["keypoints"][10] = list(wrist)
    return candidate


def test_multiframe_ball_hand_support_selects_smaller_shooter() -> None:
    candidates = {}
    ball = {}
    for frame in range(4):
        shooter = _candidate_with_wrist([300 + frame, 50, 400 + frame, 250], (390 + frame, 140))
        bystander = _candidate_with_wrist([0, 0, 240, 400], (40, 80))
        candidates[frame] = [bystander, shooter]
        ball[frame] = (390 + frame, 140, 12.0)

    selected, evidence = select_ball_supported_pose_track(candidates, ball)

    assert evidence["status"] == "AVAILABLE"
    assert evidence["support_frame_count"] == 4
    assert all(candidate["bbox"][0] >= 300 for candidate in selected.values())


def test_ball_supported_track_continues_after_nearby_track_claims_candidate() -> None:
    candidates = {}
    ball = {}
    for frame in range(3):
        shooter = _candidate_with_wrist([0, 0, 100, 200], (80, 80))
        nearby = _candidate_with_wrist([20, 0, 120, 200], (120, 180))
        candidates[frame] = [shooter, nearby]
        ball[frame] = (80, 80, 12.0)
    continuation = _candidate_with_wrist([18, 0, 118, 200], (100, 80))
    candidates[3] = [continuation]

    selected, evidence = select_ball_supported_pose_track(candidates, ball)

    assert evidence["status"] == "AVAILABLE"
    assert selected[3] is continuation


def test_single_flight_frame_and_alternating_ball_focus_do_not_lock_identity() -> None:
    candidates = {}
    alternating_ball = {}
    for frame in range(4):
        left = _candidate_with_wrist([0, 0, 100, 200], (80, 80))
        right = _candidate_with_wrist([300, 0, 400, 200], (380, 80))
        candidates[frame] = [left, right]
        alternating_ball[frame] = (80 if frame % 2 == 0 else 380, 80, 12.0)

    selected, evidence = select_ball_supported_pose_track(candidates, alternating_ball)

    assert selected == {}
    assert evidence["status"] == "WITHHELD"
    assert evidence["reason"] == "no_stable_multiframe_ball_hand_association"


def test_empty_hoop_has_no_shooter_track() -> None:
    selected, evidence = select_ball_supported_pose_track({}, {0: (100.0, 100.0, 12.0)})

    assert selected == {}
    assert evidence == {
        "status": "WITHHELD",
        "reason": "no_pose_person_candidates",
        "candidate_track_count": 0,
        "support_frame_count": 0,
    }


def test_rtmpose_adapter_preserves_original_frame_coordinates() -> None:
    class FakeModel:
        @staticmethod
        def pose_model(frame: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
            assert bboxes == [[10, 20, 90, 180]]
            points = np.asarray([[[20.0 + index, 30.0 + index] for index in range(17)]])
            return points, np.asarray([[0.9] * 17])

    adapter = object.__new__(RtmlibPoseAdapter)
    adapter.model = FakeModel()
    adapter.candidate = "rtmpose"
    pose, _ = adapter.infer(np.zeros((200, 100, 3), dtype=np.uint8), [10, 20, 90, 180])
    assert pose is not None
    assert pose["keypoints"][0] == [20.0, 30.0]
    assert pose["keypoints"][16] == [36.0, 46.0]


def test_rtmpose_adapter_missing_pose() -> None:
    class FakeModel:
        @staticmethod
        def pose_model(frame: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
            return np.empty((0, 17, 2)), np.empty((0, 17))

    adapter = object.__new__(RtmlibPoseAdapter)
    adapter.model = FakeModel()
    adapter.candidate = "rtmpose"
    pose, _ = adapter.infer(np.zeros((20, 20, 3), dtype=np.uint8), [0, 0, 10, 10])
    assert pose is None


def test_raw_localization_is_separate_from_temporal_signal() -> None:
    raw = _candidate([0, 0, 100, 200])
    raw["provenance"] = ["rtmpose-m_body7_256x192_raw"]
    rows = [{"frame_index": index, "raw_pose": copy.deepcopy(raw)} for index in range(5)]
    before = copy.deepcopy(rows)
    result = build_analysis_pose(rows, smooth=False)
    assert rows == before
    assert result[0]["analysis_pose"] is not result[0]["raw_pose"]
    assert result[0]["analysis_pose"]["raw_derived_status"] == "derived_temporal_signal"
    assert "adaptive_zero_phase_smoothing" not in result[0]["analysis_pose"]["provenance"]


def test_missing_raw_pose_does_not_alias_none() -> None:
    result = build_analysis_pose([{"frame_index": 0, "raw_pose": None}], smooth=False)
    assert result[0]["raw_pose"] is None
    assert result[0]["analysis_pose"] is None


def test_short_missing_pose_gap_is_emitted_as_estimate() -> None:
    first = _candidate([0, 0, 100, 200])
    third = _candidate([4, 0, 104, 200])
    rows = [
        {"frame_index": 0, "raw_pose": first},
        {"frame_index": 1, "raw_pose": None},
        {"frame_index": 2, "raw_pose": third},
    ]

    result = build_analysis_pose(rows, smooth=False)

    estimate = result[1]["analysis_pose"]
    assert estimate is not None
    assert estimate["raw_derived_status"] == "estimated_short_gap"
    assert estimate["pose_observation_type"] == "ESTIMATED_SHORT_GAP"
    assert "bounded_short_gap_pose_estimate" in estimate["provenance"]


def test_pose_outside_selected_person_is_rejected() -> None:
    candidate = _candidate([0, 0, 100, 200])
    pose = _candidate([300, 300, 400, 500])

    assert not _pose_matches_candidate(pose, candidate)


def test_yolo_pose_fallback_preserves_observed_candidate() -> None:
    candidate = _candidate([0, 0, 100, 200])
    pose = _candidate_pose_fallback(
        candidate,
        12.5,
        {
            "shooter_track_id": 3,
            "shooter_selection_confidence": 0.8,
            "identity_break": False,
            "crop_status": "ok",
            "selection": "temporal_shooter_continuity_with_local_ball_support",
        },
    )

    assert pose is not None
    assert pose["keypoints"] == candidate["keypoints"]
    assert pose["track_id"] == 3
    assert "yolo11_pose_selected_person_fallback_raw" in pose["provenance"]


def test_downstream_joint_angle_mapping() -> None:
    assert joint_angle(np.asarray([0.0, 0.0]), np.asarray([0.0, 1.0]), np.asarray([1.0, 1.0])) == 90.0


def main() -> None:
    test_larger_bystander_does_not_steal_track()
    test_long_gap_requires_reacquisition_and_identity_break()
    test_split_after_single_overlap_abstains_then_reacquires_with_identity_break()
    test_ball_near_shooter_beats_larger_bystander_on_initialization()
    test_ball_in_flight_does_not_pull_identity_away()
    test_reacquisition_prefers_last_shooter_over_larger_bystander()
    test_rtmpose_adapter_preserves_original_frame_coordinates()
    test_rtmpose_adapter_missing_pose()
    test_raw_localization_is_separate_from_temporal_signal()
    test_missing_raw_pose_does_not_alias_none()
    test_short_missing_pose_gap_is_emitted_as_estimate()
    test_pose_outside_selected_person_is_rejected()
    test_yolo_pose_fallback_preserves_observed_candidate()
    test_downstream_joint_angle_mapping()
    print("reference_v1 perception tests: PASS")


if __name__ == "__main__":
    main()
