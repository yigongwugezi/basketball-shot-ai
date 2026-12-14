import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.running_analysis import analyze_running_sequence


def pose_frame(index: int, fps: float = 20.0) -> dict:
    phase = 2 * math.pi * index / 20
    hip_x = 220 + index * 0.2
    shoulder_y, hip_y = 100.0, 180.0
    points = [{"name": str(i), "x": hip_x, "y": 130.0, "confidence": 0.9} for i in range(17)]
    points[5].update(x=hip_x + 8, y=shoulder_y)
    points[6].update(x=hip_x - 8, y=shoulder_y)
    points[11].update(x=hip_x + 6, y=hip_y)
    points[12].update(x=hip_x - 6, y=hip_y)
    for offset, (hip, knee, ankle) in ((0.0, (11, 13, 15)), (math.pi, (12, 14, 16))):
        wave = math.cos(phase + offset)
        points[knee].update(x=hip_x + 15 * wave, y=240)
        points[ankle].update(x=hip_x + 34 * wave, y=300 + 16 * wave)
    return {"frame_index": index, "time_s": index / fps, "pose": {"keypoints": points, "metrics": {}}}


def test_running_sequence_finds_alternating_contacts_and_evidence():
    result = analyze_running_sequence([pose_frame(i) for i in range(160)], 20.0, 640, 360)
    assert result["status"] == "AVAILABLE"
    assert len(result["contact_events"]) >= 8
    assert 100 <= result["metrics"]["cadence_spm"] <= 140
    assert result["primary_finding"]["evidence_range"]["focus_frame"] >= 0


def test_contact_detection_adapts_when_one_leg_is_foreshortened():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames:
        points = frame["pose"]["keypoints"]
        hip_x = (points[11]["x"] + points[12]["x"]) / 2
        points[16]["x"] = hip_x + (points[16]["x"] - hip_x) * 0.45

    result = analyze_running_sequence(frames, 20.0, 640, 360)
    side_counts = {
        side: sum(event["side"] == side for event in result["contact_events"])
        for side in ("left", "right")
    }

    assert result["status"] == "LIMITED"
    assert result["primary_finding"]["code"] == "CAPTURE_NOT_SIDE_VIEW"
    assert min(side_counts.values()) >= 4
    assert result["metrics"]["cadence_reliability"] == "stable"


def test_running_sequence_withholds_sparse_pose():
    frames = [{"frame_index": i, "time_s": i / 20, "pose": None} for i in range(20)]
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "INSUFFICIENT"
    assert result["metrics"] == {}


def test_vertical_camera_drift_is_not_reported_as_body_bounce():
    frames = [pose_frame(i) for i in range(160)]
    for index, frame in enumerate(frames):
        for keypoint in frame["pose"]["keypoints"]:
            keypoint["y"] += index * 1.5
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "AVAILABLE"
    assert result["metrics"]["vertical_oscillation_body_heights"] < 0.1


def test_cropped_feet_explains_failure_and_keeps_visual_evidence():
    frames = [pose_frame(i) for i in range(60)]
    for frame in frames:
        for index in (15, 16):
            frame["pose"]["keypoints"][index]["confidence"] = 0.0
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "INSUFFICIENT"
    assert result["primary_finding"]["title"] == "双脚没有一直留在画面里"
    assert result["primary_finding"]["evidence_range"] is not None


def test_withholds_when_only_one_leg_produces_contact_events():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames:
        frame["pose"]["keypoints"][16]["confidence"] = 0.0
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "INSUFFICIENT"
    assert result["primary_finding"]["title"] == "系统没有一直分清左脚和右脚"
    assert "不能可靠计算步频" in result["primary_finding"]["meaning"]
    evidence = result["primary_finding"]["evidence_range"]
    assert evidence["end_frame"] - evidence["start_frame"] >= 50


def test_periodic_other_leg_signal_recovers_after_contact_labels_collapse():
    frames = [5, 20, 34, 48, 62, 85, 107, 129, 151, 173, 195, 217, 239]
    sides = ["left", "right", "left", "right"] + ["left"] * 9
    events = [
        {"side": side, "metric_index": frame, "frame_index": frame,
         "time_s": frame / 25, "prominence": 0.1, "score": 0.3}
        for frame, side in zip(frames, sides)
    ]
    with patch("backend.running_analysis._contact_events", return_value=events):
        result = analyze_running_sequence([pose_frame(i, 25.0) for i in range(260)], 25.0, 640, 360)
    assert result["status"] == "LIMITED"
    assert result["primary_finding"]["code"] == "CAPTURE_NOT_SIDE_VIEW"
    assert 100 <= result["metrics"]["cadence_spm"] <= 140


def test_withholds_when_multiple_large_people_compete_for_tracking():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames[30:80]:
        frame["pose"]["competing_person_count"] = 2
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "INSUFFICIENT"
    assert result["primary_finding"]["title"] == "画面里有多名接近镜头的跑者"


def test_irregular_contact_intervals_mark_cadence_as_reference_only():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames:
        index = frame["frame_index"]
        frame["time_s"] = index / 20 if index < 80 else 4 + (index - 80) / 10
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["metrics"]["cadence_reliability"] == "variable"


def test_slow_playback_timebase_does_not_receive_normal_running_result():
    frames = [pose_frame(i, fps=5.0) for i in range(160)]
    result = analyze_running_sequence(frames, 5.0, 640, 360)
    assert result["status"] == "LIMITED"
    assert result["metrics"]["cadence_reliability"] == "timebase_suspect"
    assert result["primary_finding"]["code"] == "CADENCE_TIMEBASE_SUSPECT"


def test_single_missing_contact_marks_cadence_as_reference_only():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames[80:]:
        frame["time_s"] += 0.6
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["metrics"]["cadence_interval_coverage"] < 1
    assert result["metrics"]["cadence_reliability"] == "variable"


def test_rear_oblique_view_does_not_receive_side_view_diagnosis():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames:
        points = frame["pose"]["keypoints"]
        center = (points[11]["x"] + points[12]["x"]) / 2
        points[5]["x"], points[6]["x"] = center + 18, center - 18
        points[11]["x"], points[12]["x"] = center + 14, center - 14
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "LIMITED"
    assert result["primary_finding"]["code"] == "CAPTURE_NOT_SIDE_VIEW"


def test_changing_view_is_not_merged_into_one_side_view_diagnosis():
    frames = [pose_frame(i) for i in range(160)]
    for frame in frames[50:100]:
        points = frame["pose"]["keypoints"]
        center = (points[11]["x"] + points[12]["x"]) / 2
        points[5]["x"], points[6]["x"] = center + 24, center - 24
        points[11]["x"], points[12]["x"] = center + 20, center - 20
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "LIMITED"
    assert result["primary_finding"]["code"] == "CAMERA_VIEW_CHANGES"
    assert result["metrics"]["contact_count"] > 0
    assert result["metrics"]["vertical_oscillation_body_heights"] is None
    assert 45 <= result["primary_finding"]["evidence_range"]["focus_frame"] <= 105


def test_multiple_shuttle_run_turns_are_not_merged_into_one_stride_summary():
    frames = [pose_frame(i) for i in range(160)]
    for index, frame in enumerate(frames):
        shift = -index * 4 if index < 50 else -200 + (index - 50) * 4 if index < 100 else -(index - 100) * 4
        for keypoint in frame["pose"]["keypoints"]:
            keypoint["x"] += shift
    result = analyze_running_sequence(frames, 20.0, 640, 360)
    assert result["status"] == "LIMITED"
    assert result["primary_finding"]["code"] == "MULTIPLE_DIRECTION_CHANGES"
    assert result["metrics"] == {}


def test_manual_contact_review_counts_match_claimed_scores():
    review = json.loads(
        (Path(__file__).resolve().parents[1] / "research" / "running_contact_gt_v1.json").read_text(encoding="utf-8")
    )
    for clip in review["clips"]:
        matched = sum(
            any(start <= frame <= end for start, end in clip["visible_contact_windows"])
            for frame in clip["predicted_frames"]
        )
        assert matched == clip["supported_predictions"] == clip["complete_visible_contacts"]
        assert clip["precision"] == clip["recall"] == 1.0
