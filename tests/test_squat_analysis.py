import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.squat_analysis import _ankle_vertical_excursion, _bottoms_crop_feet, _camera_view, _detect_front_repetitions, _detect_repetitions, _multiple_people_dominate


def metric_rows(angles: list[float]) -> list[dict]:
    return [
        {
            "frame_index": index,
            "time_s": index / 10,
            "body_height": 100,
            "hip_x": 100,
            "hip_y": 100,
            "knee_angle_deg": angle,
            "hip_relative_knee_body_heights": 0.02 if angle < 100 else -0.12,
            "trunk_lean_deg": 28,
        }
        for index, angle in enumerate(angles)
    ]


def test_counts_two_complete_squat_cycles():
    cycle = [170, 165, 150, 130, 105, 85, 100, 125, 150, 165, 170]
    reps = _detect_repetitions(metric_rows([170] * 8 + cycle + [170] * 5 + cycle + [170] * 5))
    assert len(reps) == 2
    assert all(rep["complete"] for rep in reps)


def test_keeps_partial_rep_but_marks_depth_incomplete():
    cycle = [170, 160, 145, 135, 125, 130, 145, 160, 170]
    reps = _detect_repetitions(metric_rows([170] * 8 + cycle + [170] * 5))
    assert len(reps) == 1
    assert reps[0]["complete"] is False


def test_does_not_count_clip_that_starts_at_the_bottom():
    cycle = [170, 165, 150, 130, 105, 85, 100, 125, 150, 165, 170]
    starts_low_then_stands = [90, 90, 105, 125, 145, 165, 170]
    reps = _detect_repetitions(metric_rows(starts_low_then_stands + [170] * 4 + cycle + [170] * 4))
    assert len(reps) == 1


def test_does_not_count_bend_that_finishes_in_a_different_place():
    rows = metric_rows([170] * 6 + [155, 130, 95, 120, 145, 165, 170])
    rows[-1]["hip_x"] = 125
    assert _detect_repetitions(rows) == []


def test_camera_view_rejects_front_facing_torso_width():
    points = [{"x": 100.0, "y": 150.0, "confidence": 0.9} for _ in range(17)]
    points[5].update(x=70, y=100)
    points[6].update(x=130, y=100)
    points[11].update(x=80, y=200)
    points[12].update(x=120, y=200)
    side_view, ratio = _camera_view([{"pose": {"keypoints": points}}])
    assert ratio == 0.5
    assert side_view is False


def test_camera_view_rejects_narrow_torso_when_feet_are_widely_separated():
    points = [{"x": 100.0, "y": 150.0, "confidence": 0.9} for _ in range(17)]
    points[5].update(x=94, y=100)
    points[6].update(x=106, y=100)
    points[11].update(x=96, y=200)
    points[12].update(x=104, y=200)
    points[15].update(x=50, y=300)
    points[16].update(x=150, y=300)
    side_view, _ = _camera_view([{"pose": {"keypoints": points}}])
    assert side_view is False


def test_camera_view_rejects_back_view_near_old_boundary():
    points = [{"x": 100.0, "y": 150.0, "confidence": 0.9} for _ in range(17)]
    points[5].update(x=74, y=100)
    points[6].update(x=126, y=100)
    points[11].update(x=91, y=200)
    points[12].update(x=109, y=200)
    side_view, ratio = _camera_view([{"pose": {"keypoints": points}}])
    assert ratio == 0.35
    assert side_view is True

    points[5].update(x=68, y=100)
    points[6].update(x=132, y=100)
    points[11].update(x=90, y=200)
    points[12].update(x=110, y=200)
    side_view, ratio = _camera_view([{"pose": {"keypoints": points}}])
    assert ratio == 0.42
    assert side_view is False

    points[5].update(x=69, y=100)
    points[6].update(x=131, y=100)
    side_view, ratio = _camera_view([{"pose": {"keypoints": points}}])
    assert ratio == 0.41
    assert side_view is True


def test_front_view_counts_hip_drop_cycles_without_depth_claim():
    hip_cycle = [100, 105, 125, 155, 180, 155, 125, 105, 100]
    metrics = [
        {
            "frame_index": index,
            "time_s": index / 10,
            "body_height": 200,
            "hip_x": 100,
            "hip_y": hip_y,
            "knee_angle_deg": 175,
            "hip_relative_knee_body_heights": -0.3,
            "trunk_lean_deg": 5,
        }
        for index, hip_y in enumerate([100] * 8 + hip_cycle + [100] * 5 + hip_cycle + [100] * 5)
    ]
    reps = _detect_front_repetitions(metrics)
    assert len(reps) == 2
    assert all(rep["depth_label"] == "正面拍摄，只计次数" for rep in reps)


def test_counts_rep_that_returns_to_standing_on_final_frame():
    angles = [170] * 6 + [160, 145, 120, 90, 110, 135, 150, 170]
    reps = _detect_repetitions(metric_rows(angles))
    assert len(reps) == 1


def test_bottom_frames_at_image_edge_withhold_depth_metrics():
    keypoints = [{"x": 10, "y": 10, "confidence": 0.9} for _ in range(17)]
    keypoints[15]["y"] = keypoints[16]["y"] = 99
    frames = [{"frame_index": 20, "pose": {"keypoints": keypoints}}]
    assert _bottoms_crop_feet(frames, [{"bottom_frame": 20}], 100) is True


def test_rejects_only_when_multiple_people_persist_through_most_frames():
    crowded = [{"pose": {"competing_person_count": 2}} for _ in range(8)] + [{"pose": {"competing_person_count": 1}} for _ in range(2)]
    background_person = [{"pose": {"competing_person_count": 2}} for _ in range(4)] + [{"pose": {"competing_person_count": 1}} for _ in range(6)]
    intermittent_but_persistent = [{"pose": {"competing_person_count": 2 if index % 2 == 0 else 1}} for index in range(10)]
    assert _multiple_people_dominate(crowded) is True
    assert _multiple_people_dominate(background_person) is False
    assert _multiple_people_dominate(intermittent_but_persistent) is True


def test_large_foot_height_change_distinguishes_box_jumps_from_squats():
    frames = []
    for index, ankle_y in enumerate([300] * 8 + [220] * 8 + [300] * 8):
        points = [{"x": 100, "y": 150, "confidence": 0.9} for _ in range(17)]
        points[5]["y"] = points[6]["y"] = ankle_y - 200
        points[15]["y"] = points[16]["y"] = ankle_y
        frames.append({"frame_index": index, "pose": {"keypoints": points}})
    assert _ankle_vertical_excursion(frames) == 0.4
