import asyncio
import json
import sys
import threading
import types
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2  # Use the real shared dependency; other test modules patch it.
import numpy as np
from fastapi.testclient import TestClient

from backend.measurement import (
    BallObservationCandidate,
    BallTrackDetection,
    BallTrackEvidence,
    BallTrackFrameEvidence,
    DenseBallFrameObservation,
    DenseBallObservationEvidence,
    MeasurementStatus,
    ReleaseMeasurementResult,
    ReleaseStateEstimate,
)
from backend.near_side_metric_flight import MetricFlightResult, ReleaseEpochInterval


_stubbed_ultralytics = "ultralytics" not in sys.modules
if _stubbed_ultralytics:
    ultralytics = types.ModuleType("ultralytics")
    ultralytics.YOLO = object
    sys.modules["ultralytics"] = ultralytics

from backend import main

# Keep the lightweight ultralytics import seam local to this API test module.
# Leaving it globally installed makes unrelated tests depend on collection order.
if _stubbed_ultralytics:
    sys.modules.pop("ultralytics", None)


class AnalyzeApiTest(unittest.TestCase):
    def test_basketball_requests_remain_sequential_while_the_event_loop_is_free(self) -> None:
        async def scenario():
            entered = asyncio.Event()
            finish = asyncio.Event()
            calls = []

            async def analyze(file):
                calls.append(file)
                if file == "first":
                    entered.set()
                    await finish.wait()
                return {"file": file}

            with patch.object(main, "basketball_analysis_lock", asyncio.Lock()), patch.object(main, "_analyze_video", side_effect=analyze):
                first = asyncio.create_task(main.analyze_video("first"))
                await entered.wait()
                second = asyncio.create_task(main.analyze_video("second"))
                await asyncio.sleep(0)
                self.assertEqual(calls, ["first"])
                finish.set()
                self.assertEqual(await asyncio.gather(first, second), [{"file": "first"}, {"file": "second"}])

        asyncio.run(scenario())

    def test_public_contract_separates_eye_execution_from_publishable_evidence(self) -> None:
        derek = main.publish_p_eye_contract({
            "status": "V3_APPLIED",
            "qualification": {
                "status": "WITHHELD",
                "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence",
            },
        })
        standard = main.publish_p_eye_contract({
            "status": "V3_APPLIED",
            "qualification": {"status": "AVAILABLE"},
        })

        self.assertEqual(derek["status"], "V3_APPLIED")
        self.assertEqual(derek["execution_status"], "V3_APPLIED")
        self.assertEqual(derek["evidence_status"], "WITHHELD")
        self.assertFalse(derek["publishable"])
        self.assertEqual(standard["evidence_status"], "AVAILABLE")
        self.assertTrue(standard["publishable"])

    def test_unqualified_release_state_is_not_published_as_available_measurement(self) -> None:
        measurement = ReleaseMeasurementResult(
            status=MeasurementStatus.AVAILABLE,
            release_frame=44,
            release_state=ReleaseStateEstimate(
                status=MeasurementStatus.UNRELIABLE,
                speed_mps=None,
                qualification="UNQUALIFIED",
            ),
        ).to_dict()

        self.assertEqual(measurement["release_event_status"], "AVAILABLE")
        self.assertEqual(measurement["status"], "UNRELIABLE")
        self.assertFalse(measurement["publishable"])

    def test_video_timing_quality_accepts_normal_motion_and_withholds_long_hold(self) -> None:
        class Capture:
            def __init__(self, frames):
                self.frames = iter(frames)

            def read(self):
                try:
                    return True, next(self.frames)
                except StopIteration:
                    return False, None

            def release(self):
                pass

        normal = [np.full((48, 64, 3), index * 6, dtype=np.uint8) for index in range(40)]
        held = normal[:8] + [np.full((48, 64, 3), 80, dtype=np.uint8) for _ in range(25)] + normal[8:]
        with patch.object(main.cv2, "VideoCapture", return_value=Capture(normal)):
            available = main.assess_video_timing_quality(Path("normal.mp4"), {"fps": 30})
        with patch.object(main.cv2, "VideoCapture", return_value=Capture(held)):
            withheld = main.assess_video_timing_quality(Path("held.mp4"), {"fps": 30})

        self.assertEqual(available["status"], "AVAILABLE")
        self.assertTrue(available["supports_physical_timing"])
        self.assertEqual(withheld["status"], "WITHHELD")
        self.assertFalse(withheld["supports_physical_timing"])
        self.assertEqual(withheld["reason"], "long_near_static_frame_window")

    def test_untrusted_timing_keeps_frames_but_removes_time_and_speed(self) -> None:
        timing = {"status": "WITHHELD", "supports_physical_timing": False}
        action = main.apply_timing_quality({
            "status": "AVAILABLE",
            "release_frame": 86,
            "peak_knee_extension": {
                "frame_index": 80,
                "relative_to_release_ms": -200,
                "angular_speed_deg_s": 123.0,
            },
            "knee_to_elbow_peak_ms": 200,
            "series": [{"frame_index": 80, "time_s": 2.67}],
            "pre_release_motion_pause": {"status": "FLAGGED", "duration_ms": 900},
            "coordination_v2": {"status": "AVAILABLE"},
        }, timing)
        measurement = main.apply_timing_quality_to_measurement({
            "status": "AVAILABLE",
            "risk_flags": [],
            "measurement_quality": {"status": "AVAILABLE", "issues": []},
            "release_state": {
                "status": "AVAILABLE", "speed_mps": 8.2, "release_time": 2.9,
                "qualification": "HIGH", "release_epoch": {}, "uncertainty": {},
            },
            "trusted_flight": {"start_frame": 87, "end_frame": 96, "temporal_span_ms": 300},
            "evidence": {"actual_timestamps": [2.9, 3.0], "ensemble_velocity_disagreement_mps": 0.8},
        }, timing)

        self.assertEqual(action["release_frame"], 86)
        self.assertEqual(action["peak_knee_extension"]["frame_index"], 80)
        self.assertIsNone(action["peak_knee_extension"]["relative_to_release_ms"])
        self.assertIsNone(action["peak_knee_extension"]["angular_speed_deg_s"])
        self.assertEqual(action["pre_release_motion_pause"]["status"], "WITHHELD")
        self.assertEqual(action["coordination_v2"]["status"], "WITHHELD_TIMEBASE")
        self.assertEqual(measurement["status"], "UNRELIABLE")
        self.assertIsNone(measurement["release_state"]["speed_mps"])
        self.assertIsNone(measurement["evidence"]["ensemble_velocity_disagreement_mps"])
        self.assertIsNone(measurement["trusted_flight"]["temporal_span_ms"])
        self.assertEqual(measurement["trusted_flight"]["start_frame"], 87)

    def test_health_is_not_ready_without_a_required_model(self) -> None:
        with patch.object(main, "COCO_MODEL_PATH", Path("missing-coco.pt")):
            health = main.health()
        self.assertFalse(health["ok"])
        self.assertFalse(health["coco_model_exists"])

    def test_oversize_upload_removes_partial_temp_file(self) -> None:
        class Upload:
            filename = "shot.mp4"
            chunks = iter((b"ab", b"cd"))

            async def read(self, _size):
                return next(self.chunks, b"")

        with TemporaryDirectory() as directory:
            temp_path = Path(directory) / "partial.mp4"
            with (
                temp_path.open("wb") as temp_file,
                patch.object(main.tempfile, "NamedTemporaryFile", return_value=temp_file),
                self.assertRaises(main.HTTPException) as raised,
            ):
                asyncio.run(main.save_uploaded_video(Upload(), "upload.mp4", "too large", 3))
            self.assertEqual(raised.exception.status_code, 413)
            self.assertFalse(temp_path.exists())

    def test_upload_cleanup_removes_video_even_when_request_close_fails(self) -> None:
        class Upload:
            async def close(self):
                raise OSError("request spool close failed")

        with TemporaryDirectory() as directory:
            temp_path = Path(directory) / "complete.mp4"
            temp_path.write_bytes(b"video")
            with self.assertRaisesRegex(OSError, "spool close failed"):
                asyncio.run(main.cleanup_uploaded_video(Upload(), temp_path))
            self.assertFalse(temp_path.exists())

    def test_motion_span_does_not_hide_mid_window_movement(self) -> None:
        self.assertEqual(main._motion_span([41.3, 4.6, 10.1, 29.0, 41.4]), 36.8)

    def test_coordination_v2_organizes_cached_real_action_without_3d_claims(self) -> None:
        report_path = Path(__file__).with_name("coordination.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        result = main.build_coordination_v2(
            report["action_sequence"], float(report["metadata"]["fps"])
        )
        self.assertEqual(result["status"], "AVAILABLE")
        self.assertEqual(result["version"], "coordination_v2.0")
        self.assertTrue(result["timeline"])
        self.assertEqual(
            [event["frame_index"] for event in result["timeline"]],
            sorted(event["frame_index"] for event in result["timeline"]),
        )
        self.assertEqual(
            result["qualification"]["three_dimensional_claims"],
            "WITHHELD_MONOCULAR_2D_ONLY",
        )
        action = json.loads(json.dumps(report["action_sequence"]))
        follow_start = next(
            phase["start_frame"] for phase in action["phases"]
            if phase["key"] == "follow_through"
        )
        action["landing_observation"] = {
            "status": "AVAILABLE",
            "landing_frame": follow_start - 2,
            "stable_window_end_frame": follow_start + 2,
        }
        ordered = main.build_coordination_v2(action, float(report["metadata"]["fps"]))
        self.assertEqual(
            [phase["start_frame"] for phase in ordered["phases"]],
            sorted(phase["start_frame"] for phase in ordered["phases"]),
        )

    def test_product_action_batches_pose_without_losing_review_frames(self) -> None:
        class Capture:
            index = 0

            def set(self, _property, value):
                self.index = int(value)
                return True

            def read(self):
                frame = self.index
                self.index += 1
                return True, frame

            def release(self):
                pass

        frames = [DenseBallFrameObservation(index, index / 30, "pts", "image") for index in range(20)]
        evidence = DenseBallObservationEvidence("ok", 20, 20, fps=30, frames=frames)
        batch_sizes = []

        class PoseModel:
            def predict(self, batch, **_kwargs):
                batch_sizes.append(len(batch))
                return [SimpleNamespace(frame=frame) for frame in batch]

        def select_candidates(candidates, indices, _release):
            return {index: {"frame": candidates[index][0]["frame"]} for index in indices}

        def fake_pose_candidates(result):
            return [{"frame": result.frame}]

        with (
            patch.object(main.cv2, "VideoCapture", return_value=Capture()),
            patch.object(main, "get_pose_model", return_value=PoseModel()),
            patch.object(main, "pose_candidates", side_effect=fake_pose_candidates),
            patch.object(main, "select_product_shooter_poses", side_effect=select_candidates),
            patch.object(main, "analyze_action_sequence", return_value={"status": "AVAILABLE"}),
        ):
            enriched, action = main.build_product_action_sequence(
                Path("shot.mp4"), {"fps": 30, "frame_count": 20}, 10, evidence
            )
        self.assertEqual(batch_sizes, [8, 8, 4])
        self.assertEqual([frame.pose["frame"] for frame in enriched.frames], list(range(20)))
        self.assertEqual(action["status"], "AVAILABLE")

    def test_running_pose_sampling_streams_in_small_batches(self) -> None:
        capture = Mock()
        capture.read.side_effect = [(True, index) for index in range(50)] + [(False, None)]
        batch_sizes = []

        def fake_poses(batch):
            batch_sizes.append(len(batch))
            return [{"frame": frame} for frame in batch]

        with (
            patch.object(main.cv2, "VideoCapture", return_value=capture),
            patch.object(main, "detect_poses", side_effect=fake_poses),
        ):
            frames, sampling = main.sample_pose_sequence(
                Path("run.mp4"), {"frame_count": 50, "fps": 20}
            )
        self.assertEqual(batch_sizes, [24, 24, 2])
        self.assertEqual(len(frames), 50)
        self.assertEqual(sampling["sampled_frame_count"], 50)
        capture.release.assert_called_once_with()

    def test_wrist_rise_prefers_active_extension_over_later_held_pose(self) -> None:
        sampled = [
            {
                "index": index,
                "wrist_y": wrist_y,
                "elbow": elbow,
                "knee": knee,
                "visible": 17,
                "ball_wrist_distance": None,
            }
            for index, wrist_y, elbow, knee in (
                (0, 100, 90, 120),
                (5, 90, 100, 60),
                (10, 30, 160, 100),
                (15, 25, 175, 110),
                (20, 90, 90, 120),
                (25, 100, 90, 120),
            )
        ]
        result = main.estimate_release_from_sampled_frames(
            sampled, main.fallback_frame_indices(25, "fallback"), 25
        )
        self.assertEqual(result["release"]["frame_index"], 10)
        self.assertGreater(result["release"]["evidence"]["wrist_rise_score"], 0.5)

    def test_release_candidate_falls_back_when_sampled_pose_identity_breaks(self) -> None:
        sampled = [
            {"index": 0, "wrist_y": 100, "elbow": 90, "knee": 150, "visible": 17,
             "shooter_track_id": 1},
            {"index": 5, "wrist_y": 80, "elbow": 120, "knee": 110, "visible": 17,
             "shooter_track_id": 1},
            {"index": 10, "wrist_y": 30, "elbow": 160, "knee": 140, "visible": 17,
             "shooter_track_id": 2, "identity_break": True},
            {"index": 15, "wrist_y": 25, "elbow": 175, "knee": 150, "visible": 17,
             "shooter_track_id": 2},
        ]
        fallback = main.fallback_frame_indices(20, "fallback")

        self.assertEqual(
            main.estimate_release_from_sampled_frames(sampled, fallback, 20),
            fallback,
        )

    def test_later_knee_minimum_does_not_exclude_earlier_release_candidate(self) -> None:
        sampled = [
            {
                "index": index,
                "wrist_y": wrist_y,
                "elbow": elbow,
                "knee": knee,
                "visible": 17,
                "ball_wrist_distance": None,
            }
            for index, wrist_y, elbow, knee in (
                (0, 100, 90, 120),
                (5, 80, 100, 60),
                (10, 10, 170, 100),
                (15, 100, 90, 100),
                (20, 80, 100, 30),
                (25, 90, 90, 100),
                (30, 100, 90, 120),
            )
        ]
        result = main.estimate_release_from_sampled_frames(
            sampled, main.fallback_frame_indices(30, "fallback"), 30
        )
        self.assertEqual(result["dip"]["frame_index"], 5)
        self.assertEqual(result["release"]["frame_index"], 10)

    def test_pose_only_release_uses_extension_onset_not_late_held_follow_through(self) -> None:
        sampled = [
            {
                "index": index,
                "wrist_y": wrist_y,
                "elbow": elbow,
                "knee": knee,
                "visible": 17,
                "ball_wrist_distance": None,
            }
            for index, wrist_y, elbow, knee in (
                (0, 100, 100, 150),
                (5, 105, 95, 125),
                (10, 75, 105, 145),
                (15, 35, 125, 165),
                (20, 30, 145, 170),
                (25, 29, 170, 172),
                (30, 31, 168, 170),
                (35, 95, 100, 165),
            )
        ]

        result = main.estimate_release_from_sampled_frames(
            sampled, main.fallback_frame_indices(35, "fallback"), 35
        )

        self.assertEqual(result["release"]["frame_index"], 15)
        self.assertTrue(result["release"]["evidence"]["pose_extension_onset"])

    def test_phase_selection_requires_distinct_follow_and_landing_frames(self) -> None:
        sampled = [
            {
                "index": index,
                "wrist_y": wrist_y,
                "elbow": elbow,
                "knee": knee,
                "visible": 17,
                "ball_wrist_distance": None,
            }
            for index, wrist_y, elbow, knee in (
                (0, 100, 90, 120),
                (5, 90, 100, 50),
                (10, 80, 110, 80),
                (15, 10, 170, 100),
                (20, 100, 90, 120),
            )
        ]
        fallback = main.fallback_frame_indices(20, "fallback")
        result = main.estimate_release_from_sampled_frames(sampled, fallback, 20)
        self.assertEqual(result["release"]["selection_method"], "fallback_ratio")

    def test_ball_presence_does_not_claim_release_event_agreement(self) -> None:
        ball_only = main.build_release_fusion_diagnostic(
            42, {"status": "ok", "best_frame": {"frame_index": 43}}
        )
        self.assertEqual(ball_only["detector_ball_frame_index"], 43)
        self.assertEqual(ball_only["evidence_scope"], "ball_presence_only")
        self.assertEqual(ball_only["agreement_level"], "release_event_unverified")
        self.assertIn("release_event_unverified", ball_only["risk_flags"])

        strict = main.build_release_fusion_diagnostic(
            42, {"status": "ok", "best_frame": {"frame_index": 43}}, strict_event=True
        )
        self.assertEqual(strict["agreement_level"], "near_agreement_1")
        self.assertEqual(strict["evidence_scope"], "strict_release_event")

    def test_dense_ball_presence_repairs_empty_release_window_without_claiming_event(self) -> None:
        ball = BallObservationCandidate([10, 10, 20, 20], 15, 15, 0.42, "release_ball_yolo_hi_res+coco")
        dense = DenseBallObservationEvidence(
            "ok", 90, 1,
            frames=[DenseBallFrameObservation(
                42, 1.4, "pts", "image", selected_ball_observation=ball,
            )],
        )
        original = main.base_release_ball_evidence("no_detection", 42)
        repaired = main.add_dense_ball_presence_to_release_evidence(original, dense)
        self.assertEqual(repaired["best_frame"]["source"], ball.source)
        self.assertEqual(repaired["derived_from"], "dense_ball_observations")
        self.assertEqual(original["status"], "no_detection")
        fusion = main.build_release_fusion_diagnostic(42, repaired)
        self.assertEqual(fusion["agreement_level"], "release_event_unverified")
        self.assertNotIn("detector_no_detection", fusion["risk_flags"])

        distant = DenseBallObservationEvidence(
            "ok", 90, 1,
            frames=[DenseBallFrameObservation(
                46, 1.5, "pts", "image", selected_ball_observation=ball,
            )],
        )
        self.assertIs(main.add_dense_ball_presence_to_release_evidence(original, distant), original)

    def test_local_flight_recovers_release_discarded_by_long_gap(self) -> None:
        frames = []
        for frame_index in range(40, 51):
            pose = {
                "keypoints": [
                    {"name": "left_wrist", "x": 470, "y": 220, "confidence": 0.9},
                    {"name": "right_wrist", "x": 474, "y": 221, "confidence": 0.8},
                ],
                "metrics": {},
            }
            candidates = []
            if frame_index >= 48:
                step = frame_index - 48
                center_x, center_y = 434 - 9 * step, 158 - 10 * step
                candidates = [BallObservationCandidate(
                    [center_x - 7, center_y - 7, center_x + 7, center_y + 7],
                    center_x, center_y, 0.3, "coco",
                )]
            frames.append(DenseBallFrameObservation(
                frame_index, frame_index / 30, "pts", "image",
                general_ball_candidates=candidates,
                pose=pose,
            ))
        evidence = DenseBallObservationEvidence(
            "ok", 70, len(frames), fps=30, frames=frames,
        )

        recovered, event = main.recover_release_from_local_flight(evidence, 62)

        self.assertEqual(event["release_frame"], 45)
        self.assertEqual(event["evidence_scope"], "strict_release_event")
        self.assertEqual(
            [frame.frame_index for frame in recovered.frames if frame.selected_ball_observation],
            [48, 49, 50],
        )

    def test_local_flight_can_verify_an_accurate_pose_anchor(self) -> None:
        frames = []
        for frame_index in range(32, 41):
            pose = {"keypoints": [
                {"name": "right_wrist", "x": 100, "y": 100, "confidence": 0.9},
            ], "metrics": {}}
            candidates = []
            if frame_index >= 37:
                step = frame_index - 37
                candidates = [BallObservationCandidate(
                    [108 + 10 * step, 88 - 10 * step, 112 + 10 * step, 92 - 10 * step],
                    110 + 10 * step, 90 - 10 * step, 0.4, "release_ball_yolo_hi_res",
                )]
            frames.append(DenseBallFrameObservation(
                frame_index, frame_index / 30, "pts", "image",
                release_ball_candidates=candidates, pose=pose,
            ))
        evidence = DenseBallObservationEvidence("ok", 50, len(frames), fps=30, frames=frames)

        _, event = main.recover_release_from_local_flight(evidence, 36)

        self.assertEqual(event["release_frame"], 37)

    def test_direct_hand_ball_separation_recovers_release(self) -> None:
        centers = {34: (102, 100), 35: (108, 96), 36: (118, 90)}
        frames = []
        for frame_index in range(32, 39):
            candidates = []
            if frame_index in centers:
                x, y = centers[frame_index]
                candidates = [BallObservationCandidate(
                    [x - 5, y - 5, x + 5, y + 5], x, y, 0.5,
                    "release_ball_yolo_hi_res",
                )]
            frames.append(DenseBallFrameObservation(
                frame_index, frame_index / 30, "pts", "image",
                release_ball_candidates=candidates,
                pose={"keypoints": [
                    {"name": "right_wrist", "x": 100, "y": 100, "confidence": 0.9},
                ], "metrics": {}},
            ))
        evidence = DenseBallObservationEvidence("ok", 50, len(frames), fps=30, frames=frames)

        recovered, event = main.recover_release_from_local_flight(evidence, 36)

        self.assertEqual(event["release_frame"], 36)
        self.assertEqual(event["source"], "dense_hand_linked_direct_separation")
        self.assertEqual(recovered.unique_selected_observation_count, 3)

    def test_local_flight_bridges_one_wrong_background_ball_frame(self) -> None:
        centers = {33: (536, 151), 34: (535, 142), 35: (125, 68),
                   36: (516, 96), 37: (505, 76), 38: (495, 59), 39: (474, 38)}
        wrists = {33: (523, 160), 34: (521, 157), 35: (525, 151),
                  36: (513, 133), 37: (512, 130), 38: (521, 134), 39: (526, 139)}
        frames = []
        for index in range(30, 41):
            x, y = wrists.get(index, (515, 180))
            ball = centers.get(index)
            candidates = [BallObservationCandidate(
                [ball[0] - 17, ball[1] - 17, ball[0] + 17, ball[1] + 17],
                ball[0], ball[1], 0.5, "release_ball_yolo",
            )] if ball else []
            frames.append(DenseBallFrameObservation(
                index, index / 25, "pts", "image",
                release_ball_candidates=candidates,
                pose={"keypoints": [{"name": "right_wrist", "x": x, "y": y,
                                      "confidence": 0.9}], "metrics": {}},
            ))
        evidence = DenseBallObservationEvidence("ok", 103, len(frames), fps=25, frames=frames)

        recovered, event = main.recover_release_from_local_flight(evidence, 30)

        self.assertEqual(event["release_frame"], 37)
        self.assertEqual(event["source"], "dense_hand_linked_local_flight")
        self.assertEqual([frame.frame_index for frame in recovered.frames
                          if frame.selected_ball_observation], [37, 38, 39])

        generic_only = DenseBallObservationEvidence(
            "ok", 103, len(frames), fps=25,
            frames=[DenseBallFrameObservation(
                frame.frame_index, frame.timestamp, frame.timestamp_source, frame.image_data_url,
                general_ball_candidates=[BallObservationCandidate(
                    candidate.bbox, candidate.center_x_px, candidate.center_y_px,
                    candidate.confidence, "coco",
                ) for candidate in frame.release_ball_candidates],
                pose=frame.pose,
            ) for frame in frames],
        )
        _, generic_event = main.recover_release_from_local_flight(generic_only, 30)
        self.assertIsNone(generic_event)

    def test_local_release_ignores_distant_static_ball_candidate(self) -> None:
        frames = []
        for index, (x, y) in enumerate(((100, 100), (106, 95), (114, 88)), 42):
            near = BallObservationCandidate(
                [x - 5, y - 5, x + 5, y + 5], x, y, 0.3,
                "release_ball_yolo_hi_res",
            )
            static = BallObservationCandidate(
                [495, 295, 505, 305], 500, 300, 0.8,
                "release_ball_yolo_hi_res",
            )
            frames.append(DenseBallFrameObservation(
                index, index / 30, "pts", "image",
                release_ball_candidates=[near, static],
                pose={"keypoints": [
                    {"name": "right_wrist", "x": 100, "y": 100, "confidence": 0.9},
                ], "metrics": {}},
            ))
        evidence = DenseBallObservationEvidence("ok", 70, len(frames), fps=30, frames=frames)

        recovered, event = main.recover_release_from_local_flight(evidence, 43)

        self.assertEqual(event["release_frame"], 44)
        self.assertEqual(
            [round(frame.selected_ball_observation.center_x_px) for frame in recovered.frames],
            [100, 106, 114],
        )
        ambiguous = DenseBallObservationEvidence(
            "ok", 70, len(frames), fps=30,
            frames=[replace(
                frame,
                release_ball_candidates=frame.release_ball_candidates + [
                    BallObservationCandidate([102, 101, 112, 111], 107, 106, 0.4,
                                             "release_ball_yolo_hi_res"),
                ],
            ) for frame in frames],
        )
        self.assertIsNone(main.recover_release_from_local_flight(ambiguous, 43)[1])

        # A static false candidate in the one-frame detection gap must not
        # break the actual hand-linked sequence.
        gap = replace(
            frames[1],
            release_ball_candidates=[frames[1].release_ball_candidates[1]],
        )
        last = replace(
            frames[2], frame_index=45, timestamp=45 / 30,
            release_ball_candidates=[
                BallObservationCandidate([117, 76, 127, 86], 122, 81, 0.3,
                                         "release_ball_yolo_hi_res"),
                frames[2].release_ball_candidates[1],
            ],
        )
        with_gap = DenseBallObservationEvidence(
            "ok", 70, 4, fps=30,
            frames=[frames[0], gap, frames[2], last],
        )
        self.assertIsNotNone(main.recover_release_from_local_flight(with_gap, 43)[1])

    def test_release_window_reads_consecutive_frames_from_one_capture(self) -> None:
        capture = Mock()
        capture.read.side_effect = [(True, index) for index in range(39, 46)]
        with (
            patch.object(main.cv2, "VideoCapture", return_value=capture) as open_video,
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(
                main,
                "best_release_ball_detection",
                side_effect=lambda frame: {
                    "confidence": 0.9 if frame == 42 else 0.0,
                    "bbox": [1, 2, 3, 4] if frame == 42 else None,
                    "has_detection": frame == 42,
                    "status": "ok" if frame == 42 else "no_detection",
                },
            ),
        ):
            evidence = main.build_release_ball_evidence(
                Path("shot.mp4"), {"frame_count": 90}, 42
            )
        open_video.assert_called_once()
        capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 39)
        self.assertEqual(capture.read.call_count, 7)
        capture.release.assert_called_once()
        self.assertEqual(evidence["best_frame"]["frame_index"], 42)

    def test_candidate_frames_reuse_one_video_capture(self) -> None:
        capture = Mock()
        capture.set.return_value = True
        capture.read.return_value = (True, object())
        with (
            patch.object(main.cv2, "VideoCapture", return_value=capture) as open_video,
            patch.object(main, "detect_shooter_poses", side_effect=lambda frames, _selector=None: [None] * len(frames)) as pose_batch,
        ):
            result = main.candidate_frame_indices(Path("shot.mp4"), {"frame_count": 180})
        open_video.assert_called_once()
        self.assertEqual(capture.set.call_count, 25)
        self.assertEqual([len(call.args[0]) for call in pose_batch.call_args_list], [8, 8, 8, 1])
        capture.release.assert_called_once()
        self.assertEqual(result["release"]["frame_index"], 90)

    def test_video_metadata_counts_decodable_frames_when_container_overreports(self) -> None:
        properties = {
            cv2.CAP_PROP_FPS: 30,
            cv2.CAP_PROP_FRAME_COUNT: 10,
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
        }
        probe = SimpleNamespace(
            isOpened=lambda: True,
            get=lambda key: properties[key],
            set=lambda *_: True,
            read=lambda: (False, None),
            release=lambda: None,
        )
        remaining = iter([True] * 6 + [False])
        recount = SimpleNamespace(grab=lambda: next(remaining), release=lambda: None)
        with patch.object(main.cv2, "VideoCapture", side_effect=[probe, recount]):
            metadata = main.video_metadata(Path("shot.mp4"))
        self.assertEqual(metadata["frame_count"], 6)
        self.assertEqual(metadata["duration"], 0.2)

    def test_video_metadata_returns_user_facing_error_for_unreadable_video(self) -> None:
        capture = Mock()
        capture.isOpened.return_value = False
        with (
            patch.object(main.cv2, "VideoCapture", return_value=capture),
            self.assertRaises(main.HTTPException) as raised,
        ):
            main.video_metadata(Path("broken.mp4"))
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("无法读取这个视频", raised.exception.detail)
        capture.release.assert_called_once_with()

    def test_single_frame_read_releases_capture_when_decoder_raises(self) -> None:
        capture = Mock()
        capture.read.side_effect = cv2.error("decoder failed")
        with (
            patch.object(main.cv2, "VideoCapture", return_value=capture),
            self.assertRaises(cv2.error),
        ):
            main.read_frame(Path("broken.mp4"), 3)
        capture.release.assert_called_once_with()

    def test_frame_timestamp_releases_capture_and_falls_back_when_decoder_raises(self) -> None:
        capture = Mock()
        capture.read.side_effect = cv2.error("decoder failed")
        with patch.object(main.cv2, "VideoCapture", return_value=capture):
            timestamp, source = main.frame_timestamp(Path("broken.mp4"), 15, 30)
        self.assertEqual((timestamp, source), (0.5, "fps_fallback"))
        capture.release.assert_called_once_with()

    def test_action_sequence_accepts_product_pose_shape(self) -> None:
        pose = {
            "keypoints": [
                {"name": name, "x": float(index), "y": float(index), "confidence": 1.0}
                for index, name in enumerate(main.KEYPOINT_NAMES)
            ],
            "metrics": {"shooting_side": "right"},
        }
        self.assertIs(main.action_product_pose(pose), pose)

    def test_summary_metrics_describe_visible_angles_without_raw_side_or_missing_values(self) -> None:
        for side, label in [("right", "右手"), ("left", "左手"), (None, "还没看准")]:
            frames = [{"key": "release", "detections": [], "pose": {"metrics": {
                "shooting_side": side, "shooting_elbow_angle": 158.6,
            }}}]
            metrics = main.summarize_metrics_v2(frames)
            elbow = next(item for item in metrics if item["title"] == "出手帧肘角")
            self.assertIn(label, elbow["detail"])
            self.assertIn("158.6°", elbow["detail"])
            self.assertNotIn("right", elbow["detail"])
            self.assertNotIn("left", elbow["detail"])
            self.assertTrue(metrics[0]["detail"].startswith("1 个关键画面"))
        frames = [{"key": key, "detections": [], "pose": {"metrics": {}}}
                  for key in ("release", "dip", "follow_through")]
        metrics = main.summarize_metrics_v2(frames)
        for item in metrics:
            self.assertNotIn("None", item["detail"])
        for title in ("出手帧肘角", "下沉帧膝角", "上身倾斜"):
            item = next(item for item in metrics if item["title"] == title)
            self.assertEqual(item["state"], "warn")
            self.assertIn("没", item["detail"])

    def test_dense_review_images_are_served_outside_analysis_json(self) -> None:
        analysis_id = "a" * 64
        payload = {
            "frames": [{
                "frame_index": 12,
                "image_data_url": "data:image/jpeg;base64,YWJj",
            }]
        }

        published = main.publish_analysis_frame_images(payload, analysis_id)

        self.assertEqual(
            published["frames"][0]["image_data_url"],
            f"/api/analysis-media/{analysis_id}/frame/12.jpg",
        )
        self.assertEqual(published["frame_media"]["frame_count"], 1)
        response = TestClient(main.app).get(published["frames"][0]["image_data_url"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"abc")
        self.assertEqual(response.headers["content-type"], "image/jpeg")

    def test_clear_dribble_is_not_reported_as_shot(self) -> None:
        action = {
            "status": "AVAILABLE",
            "follow_through_arm_evidence": {"wrist_above_shoulder_fraction": 0.0},
            "loading_to_release_motion": {
                "knee_extension_deg": 0.0,
                "elbow_extension_deg": 0.0,
            },
            "release_height_body_heights": 0.57,
        }
        eye = {"qualification": {
            "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence"
        }}

        result = main.withhold_clear_non_shot(action, eye)

        self.assertEqual(result["status"], "WITHHELD_NO_SHOT")

    def test_research_eye_rejects_a_different_visible_player(self) -> None:
        product = {"keypoints": [
            {"x": 550.0, "y": 100.0 if i == 0 else 350.0 if i >= 15 else 250.0,
             "confidence": 0.9}
            for i in range(17)
        ]}
        eye_pose = {
            "person_count": 3,
            "keypoints": [[320.0, 100.0 if i == 0 else 350.0 if i >= 15 else 250.0]
                          for i in range(17)],
            "confidence": [0.9] * 17,
        }
        eye = {"strict_release_frame": 71,
               "pose_track": [{"frame_index": 71, "pose": eye_pose}]}

        self.assertEqual(main.p_eye_shooter_pose_mismatch(eye, product)["status"], "MISMATCH")
        eye_pose["keypoints"][11][0] = eye_pose["keypoints"][12][0] = 550.0
        self.assertEqual(main.p_eye_shooter_pose_mismatch(eye, product)["status"], "MATCH")
        eye_pose["person_count"] = 1
        self.assertIsNone(main.p_eye_shooter_pose_mismatch(eye, product))

    def test_pose_shot_intent_survives_missing_ball_flight(self) -> None:
        action = {
            "status": "AVAILABLE",
            "follow_through_arm_evidence": {"wrist_above_shoulder_fraction": 0.86},
            "loading_to_release_motion": {
                "knee_extension_deg": 22.0,
                "elbow_extension_deg": 38.0,
            },
            "release_height_body_heights": 1.25,
        }
        eye = {"qualification": {
            "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence"
        }}

        self.assertIs(main.withhold_clear_non_shot(action, eye), action)

    def test_static_rim_lock_is_not_reported_as_a_shot(self) -> None:
        action = {
            "status": "AVAILABLE",
            "follow_through_arm_evidence": {"wrist_above_shoulder_fraction": 0.0},
            "loading_to_release_motion": {
                "knee_extension_deg": 6.9,
                "elbow_extension_deg": 32.8,
            },
            "release_height_body_heights": 1.323,
            "hand_ball_distance_body_heights_at_release": 0.484,
        }
        eye = {"qualification": {
            "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence"
        }}

        result = main.withhold_clear_non_shot(action, eye)

        self.assertEqual(result["status"], "WITHHELD_NO_SHOT")
        self.assertEqual(
            result["evidence"]["hand_ball_distance_body_heights_at_release"],
            0.484,
        )

    def test_downward_dribble_track_is_not_free_flight(self) -> None:
        action = {
            "status": "AVAILABLE",
            "follow_through_arm_evidence": {"wrist_above_shoulder_fraction": 0.0},
            "loading_to_release_motion": {
                "knee_extension_deg": 19.0,
                "elbow_extension_deg": 48.0,
            },
            "release_height_body_heights": 0.19,
        }
        eye = {
            "strict_release_frame": 10,
            "qualification": {"status": "AVAILABLE"},
            "track": [
                {
                    "frame_index": 10,
                    "observation_type": "OBSERVED_MULTI_EYE",
                    "center_y_px": 100.0,
                    "apparent_short_side_px": 10.0,
                },
                {
                    "frame_index": 13,
                    "observation_type": "OBSERVED_MULTI_EYE",
                    "center_y_px": 118.0,
                    "apparent_short_side_px": 10.0,
                },
            ],
        }

        result = main.withhold_clear_non_shot(action, eye)

        self.assertEqual(result["status"], "WITHHELD_NO_SHOT")
        self.assertEqual(result["evidence"]["initial_downward_motion_diameters"], 1.8)

    def test_rejected_shot_cannot_expose_candidate_flight_as_ready(self) -> None:
        quality = {
            "flight_trajectory_ready": True,
            "free_flight": {"start_frame": 79, "end_frame": 94, "coverage": 1.0},
        }

        result = main.gate_trajectory_for_no_shot(
            quality,
            {"status": "WITHHELD_NO_SHOT"},
        )

        self.assertFalse(result["flight_trajectory_ready"])
        self.assertIn("不把零散的篮球位置连成球路", result["reason"])

    def test_interactive_product_defaults_do_not_depend_on_shell_flags(self) -> None:
        with patch.dict(main.os.environ, {}, clear=True):
            self.assertFalse(main.release_ball_detector_enabled())
            self.assertEqual(
                main.configured_release_ball_model_path(),
                main.DEFAULT_RELEASE_BALL_MODEL_PATH,
            )
            self.assertFalse(main.p_eye_v3_enabled())
        self.assertEqual(
            main.P_EYE_V3_TIMEOUT_SECONDS,
            900 if main.torch is None or not main.torch.cuda.is_available() else 300,
        )

    def test_disabled_specialist_does_not_load_optional_weights(self) -> None:
        with (
            patch.dict(main.os.environ, {"ENABLE_RELEASE_BALL_DETECTOR": "0"}, clear=True),
            patch.object(main, "YOLO") as loader,
        ):
            model, path, status = main.get_release_ball_model()

        self.assertIsNone(model)
        self.assertEqual(path, main.DEFAULT_RELEASE_BALL_MODEL_PATH)
        self.assertEqual(status, "disabled_by_configuration")
        loader.assert_not_called()

    def test_product_capture_guidance_matches_the_upload_page(self) -> None:
        checks = main.quality_checks_v2({
            "duration": 10.0,
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
        })

        self.assertEqual(checks[0]["state"], "ok")
        self.assertIn("3–10 秒", checks[0]["detail"])
        self.assertEqual(checks[2]["state"], "ok")
        self.assertEqual(checks[2]["label"], "可用")
        self.assertIn("可以分析主要动作", checks[2]["detail"])
        withheld = main.quality_checks_v2({
            "duration": 10.0, "width": 1920, "height": 1080, "fps": 30.0,
        }, timing_quality={"supports_physical_timing": False})
        self.assertEqual(withheld[3]["label"], "时序暂停")
        self.assertIn("不换算毫秒", withheld[3]["detail"])

    def test_research_eye_is_opt_in_for_interactive_requests(self) -> None:
        with patch.dict(main.os.environ, {"ENABLE_P_EYE_V3": ""}):
            self.assertFalse(main.p_eye_v3_enabled())
        with patch.dict(main.os.environ, {"ENABLE_P_EYE_V3": "1"}):
            self.assertTrue(main.p_eye_v3_enabled())

    def test_research_eye_releases_completed_local_models_before_launch(self) -> None:
        saved = (
            main.custom_model, main.coco_model, main.pose_model,
            main.running_display_pose_model, main.release_ball_model, main.release_ball_model_path,
        )
        try:
            main.custom_model = main.coco_model = main.pose_model = object()
            main.running_display_pose_model = object()
            main.release_ball_model = object()
            main.release_ball_model_path = Path("weights.pt")
            with (
                patch.object(main.gc, "collect") as collect,
                patch.object(main.torch.cuda, "is_available", return_value=True),
                patch.object(main.torch.cuda, "empty_cache") as empty_cache,
            ):
                main.release_cached_inference_models()
            self.assertIsNone(main.custom_model)
            self.assertIsNone(main.coco_model)
            self.assertIsNone(main.pose_model)
            self.assertIsNone(main.running_display_pose_model)
            self.assertIsNone(main.release_ball_model)
            self.assertIsNone(main.release_ball_model_path)
            collect.assert_called_once_with()
            empty_cache.assert_called_once_with()
        finally:
            (
                main.custom_model, main.coco_model, main.pose_model,
                main.running_display_pose_model, main.release_ball_model, main.release_ball_model_path,
            ) = saved

    def test_research_eye_runner_is_time_bounded_and_cached(self) -> None:
        self.assertIn(
            f'"runner_revision": "{main.P_EYE_PRODUCT_RUNNER_REVISION}"',
            main.P_EYE_V3_RUNNER.read_text(encoding="utf-8"),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            calls = []

            def fake_popen(command, **kwargs):
                self.assertEqual(command[0], main.sys.executable)
                if '--product-pose-context' in command:
                    context = json.loads(Path(command[command.index('--product-pose-context')+1]).read_text(encoding='utf-8'))
                    self.assertEqual(context['source_video_sha256'], main.hashlib.sha256(b'test-video').hexdigest())
                    self.assertEqual(context['frames'][0]['frame_index'], 5)
                output = Path(command[command.index("--output-dir") + 1])
                (output / "P_EYE_PRODUCT_V3_RESULT.json").write_text(
                    json.dumps({
                        "track": [], "status": "V3_APPLIED",
                        "qualification": {"status": "AVAILABLE"},
                        "runner_revision": main.P_EYE_PRODUCT_RUNNER_REVISION,
                    }),
                    encoding="utf-8",
                )
                return SimpleNamespace(wait=lambda timeout: calls.append(timeout) or 0)

            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(root / "cache"),
                    "P_EYE_V3_TIMEOUT_SECONDS": "7",
                }),
                patch.object(main.subprocess, "Popen", side_effect=fake_popen),
            ):
                first = main.run_p_eye_v3(video)
                second = main.run_p_eye_v3(video)
                changed_anchor = main.run_p_eye_v3(video, pose_release_hint=5)
                repeated_anchor = main.run_p_eye_v3(video, pose_release_hint=5)
                pose_frames = [{'frame_index': 5, 'pose': {'keypoints': []}}]
                changed_pose = main.run_p_eye_v3(video, pose_release_hint=5, product_pose_frames=pose_frames)
                repeated_pose = main.run_p_eye_v3(video, pose_release_hint=5, product_pose_frames=pose_frames)

        self.assertEqual(calls, [7.0, 7.0, 7.0])
        self.assertEqual(first["cache_status"], "MISS_STORED")
        self.assertEqual(second["cache_status"], "HIT")
        self.assertEqual(changed_anchor["cache_status"], "MISS_STORED")
        self.assertEqual(repeated_anchor["cache_status"], "HIT")
        self.assertEqual(changed_pose['cache_status'], 'MISS_STORED')
        self.assertEqual(repeated_pose['cache_status'], 'HIT')

    def test_old_runner_eye_cache_is_refreshed_once(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            cache = root / "cache"
            cache.mkdir()
            digest = main.hashlib.sha256(b"test-video").hexdigest()
            request_context_sha256 = main.hashlib.sha256(main.json.dumps(
                {"pose_release_hint": None, "product_release_pose": None},
                ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            (cache / f"{digest}-{main.P_EYE_PRODUCT_CACHE_VERSION}.json").write_text(
                json.dumps({
                    "status": "V3_APPLIED",
                    "qualification": {"status": "AVAILABLE"},
                    "strict_release_frame": 19,
                    "runner_revision": "pose-sidecar-anchor-v20-release-bounded-identity",
                    "request_context_sha256": request_context_sha256,
                }), encoding="utf-8"
            )
            calls = []

            def fake_popen(command, **kwargs):
                calls.append(command)
                output = Path(command[command.index("--output-dir") + 1])
                (output / "P_EYE_PRODUCT_V3_RESULT.json").write_text(
                    json.dumps({
                        "status": "V3_IDENTITY_CONTINUITY_WITHHELD",
                        "qualification": {"status": "WITHHELD"},
                        "strict_release_frame": None,
                        "runner_revision": main.P_EYE_PRODUCT_RUNNER_REVISION,
                    }), encoding="utf-8"
                )
                return SimpleNamespace(wait=lambda timeout: 0)

            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(cache),
                }),
                patch.object(main.subprocess, "Popen", side_effect=fake_popen),
            ):
                first = main.run_p_eye_v3(video)
                second = main.run_p_eye_v3(video)

        self.assertEqual(len(calls), 1)
        self.assertEqual(first["cache_status"], "MISS_STORED")
        self.assertIsNone(first["strict_release_frame"])
        self.assertEqual(first["runner_revision"], main.P_EYE_PRODUCT_RUNNER_REVISION)
        self.assertEqual(second["cache_status"], "HIT")

    def test_mismatched_runner_result_is_not_published_or_cached(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            cache = root / "cache"

            def fake_popen(command, **kwargs):
                output = Path(command[command.index("--output-dir") + 1])
                (output / "P_EYE_PRODUCT_V3_RESULT.json").write_text(
                    json.dumps({
                        "status": "V3_APPLIED",
                        "qualification": {"status": "AVAILABLE"},
                        "strict_release_frame": 19,
                        "runner_revision": "pose-sidecar-anchor-v20-release-bounded-identity",
                    }), encoding="utf-8",
                )
                return SimpleNamespace(wait=lambda timeout: 0)

            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(cache),
                }),
                patch.object(main.subprocess, "Popen", side_effect=fake_popen),
                self.assertRaisesRegex(RuntimeError, "runner revision mismatch"),
            ):
                main.run_p_eye_v3(video)

            self.assertEqual(list(cache.glob("*.json")), [])

    def test_corrupt_research_eye_cache_is_recomputed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            cache = root / "cache"
            cache.mkdir()
            digest = main.hashlib.sha256(b"test-video").hexdigest()
            cache_path = cache / f"{digest}-{main.P_EYE_PRODUCT_CACHE_VERSION}.json"
            cache_path.write_bytes(b"\xff")
            calls = []

            def fake_popen(command, **kwargs):
                calls.append(command)
                output = Path(command[command.index("--output-dir") + 1])
                (output / "P_EYE_PRODUCT_V3_RESULT.json").write_text(
                    json.dumps({
                        "status": "V3_APPLIED",
                        "qualification": {"status": "AVAILABLE"},
                        "runner_revision": main.P_EYE_PRODUCT_RUNNER_REVISION,
                    }),
                    encoding="utf-8",
                )
                return SimpleNamespace(wait=lambda timeout: 0)

            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(cache),
                }),
                patch.object(main.subprocess, "Popen", side_effect=fake_popen),
            ):
                result = main.run_p_eye_v3(video)
            cached_status = json.loads(cache_path.read_text(encoding="utf-8"))["status"]
            temporary_cache_files = list(cache.glob("*.tmp"))

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["cache_status"], "MISS_STORED")
        self.assertEqual(cached_status, "V3_APPLIED")
        self.assertEqual(temporary_cache_files, [])

    def test_research_eye_cache_write_failure_removes_temporary_file(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            cache = root / "cache"

            def fake_popen(command, **kwargs):
                output = Path(command[command.index("--output-dir") + 1])
                (output / "P_EYE_PRODUCT_V3_RESULT.json").write_text(
                    json.dumps({
                        "status": "V3_APPLIED",
                        "runner_revision": main.P_EYE_PRODUCT_RUNNER_REVISION,
                    }), encoding="utf-8",
                )
                return SimpleNamespace(wait=lambda timeout: 0)

            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(cache),
                }),
                patch.object(main.subprocess, "Popen", side_effect=fake_popen),
                patch.object(main.json, "dump", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                main.run_p_eye_v3(video)
            temporary_cache_files = list(cache.glob("*.tmp"))

        self.assertEqual(temporary_cache_files, [])

    def test_temporal_anchor_cache_with_future_candidate_frame_is_recomputed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            cache = root / "cache"
            cache.mkdir()
            digest = main.hashlib.sha256(b"test-video").hexdigest()
            (cache / f"{digest}-{main.P_EYE_PRODUCT_CACHE_VERSION}.json").write_text(
                json.dumps({
                    "status": "V3_APPLIED",
                    "runner_revision": "pose-sidecar-anchor-v14-reverse-window",
                    "anchor": {
                        "frame": 42,
                        "candidate_id": "f43:c1",
                        "source": "pose_sidecar_temporal_launch",
                    },
                }), encoding="utf-8",
            )
            calls = []

            def fake_popen(command, **kwargs):
                calls.append(command)
                output = Path(command[command.index("--output-dir") + 1])
                (output / "P_EYE_PRODUCT_V3_RESULT.json").write_text(
                    json.dumps({
                        "status": "V3_APPLIED",
                        "qualification": {"status": "AVAILABLE"},
                        "runner_revision": main.P_EYE_PRODUCT_RUNNER_REVISION,
                    }),
                    encoding="utf-8",
                )
                return SimpleNamespace(wait=lambda timeout: 0)

            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(cache),
                }),
                patch.object(main.subprocess, "Popen", side_effect=fake_popen),
            ):
                result = main.run_p_eye_v3(video)

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["cache_status"], "MISS_STORED")

    def test_research_eye_timeout_terminates_process_tree(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "shot.mp4"
            video.write_bytes(b"test-video")
            process = SimpleNamespace(
                pid=123,
                wait=Mock(side_effect=[
                    main.subprocess.TimeoutExpired("runner", 1), 0
                ]),
            )
            with (
                patch.dict(main.os.environ, {
                    "P_EYE_PRODUCT_TEMP_DIR": str(root / "work"),
                    "P_EYE_PRODUCT_CACHE_DIR": str(root / "cache"),
                    "P_EYE_V3_TIMEOUT_SECONDS": "1",
                }),
                patch.object(main.subprocess, "Popen", return_value=process),
                patch.object(main.subprocess, "run") as terminate_tree,
                patch.object(main.os, "killpg", create=True) as kill_group,
            ):
                with self.assertRaises(main.subprocess.TimeoutExpired):
                    main.run_p_eye_v3(video)
            self.assertEqual(process.wait.call_count, 2)
            if main.os.name == "nt":
                self.assertEqual(terminate_tree.call_args.args[0], [
                    "taskkill", "/T", "/F", "/PID", "123"
                ])
            else:
                kill_group.assert_called_once_with(123, main.signal.SIGKILL)

    def test_research_eye_failure_keeps_runner_diagnostic_tail(self) -> None:
        failure = main.subprocess.CalledProcessError(1, ["runner"], output="CUDA out of memory")
        self.assertIn("CUDA out of memory", main.p_eye_failure_message(failure))
        self.assertIn("ValueError", main.p_eye_failure_message(ValueError("bad input")))

    def test_action_sequence_uses_nearest_pose_when_release_pose_is_missing(self) -> None:
        pose_track = []
        for frame_index in range(20, 60):
            pose = None if frame_index == 40 else {
                "metrics": {
                    "shooting_side": "left",
                    "shooting_elbow_angle": 100 + frame_index,
                    "min_knee_angle": 120 + abs(frame_index - 35),
                    "torso_lean_deg": 8.0,
                },
                "keypoints": [
                    {"name": "nose", "x": 10.0, "y": 10.0, "confidence": 0.9},
                    {"name": "left_shoulder", "x": 20.0, "y": 40.0, "confidence": 0.9},
                    {"name": "left_elbow", "x": 25.0, "y": 35.0, "confidence": 0.9},
                    {"name": "left_wrist", "x": 20.0, "y": 30.0, "confidence": 0.9},
                    {"name": "left_hip", "x": 10.0, "y": 70.0, "confidence": 0.9},
                    {"name": "right_hip", "x": 20.0, "y": 70.0, "confidence": 0.9},
                    {"name": "left_ankle", "x": 10.0, "y": 110.0, "confidence": 0.9},
                    {"name": "right_ankle", "x": 20.0, "y": 110.0, "confidence": 0.9},
                ],
            }
            pose_track.append({"frame_index": frame_index, "pose": pose})
        result = {
            "strict_release_frame": 40,
            "pose_track": pose_track,
            "track": [{
                "frame_index": frame_index,
                "center_x_px": 25,
                "center_y_px": 30 if frame_index == 40 else 60,
                "observation_type": "OBSERVED_TEST",
            } for frame_index in range(20, 60)],
        }
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            action = main.analyze_action_sequence(result, 30.0)

        self.assertEqual(action["status"], "AVAILABLE")
        self.assertEqual(action["release_pose_frame"], 39)
        self.assertEqual(action["release_pose_frame_offset"], -1)
        self.assertEqual(action["deepest_knee_bend"]["frame_index"], 35)
        self.assertEqual(action["phases"][1]["start_frame"], 35)
        self.assertEqual(action["phases"][2]["start_frame"], 40)
        self.assertAlmostEqual(action["hand_ball_distance_body_heights_at_release"], 0.05, places=3)
        self.assertAlmostEqual(action["release_height_body_heights"], 0.8, places=3)
        self.assertAlmostEqual(action["ball_lift_body_heights"], 0.3, places=3)
        self.assertIsNotNone(action["follow_through_arm_evidence"])
        self.assertEqual(action["follow_through_arm_evidence"]["wrist_above_shoulder_fraction"], 1.0)
        for key in (
            "post_release_elbow_extension",
            "post_release_lateral_drift",
            "landing_observation",
            "pre_release_motion_pause",
            "late_ball_lift_sequence",
            "pre_release_ball_path",
        ):
            self.assertIn(key, action)

        deepest_at_release = json.loads(json.dumps(result))
        release_pose = json.loads(json.dumps(deepest_at_release["pose_track"][19]["pose"]))
        for row in deepest_at_release["pose_track"]:
            if row["pose"]:
                row["pose"]["metrics"]["min_knee_angle"] = 170
        release_pose["metrics"]["min_knee_angle"] = 100
        deepest_at_release["pose_track"][20]["pose"] = release_pose
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            no_drive = main.analyze_action_sequence(deepest_at_release, 30.0)
        self.assertEqual(no_drive["deepest_knee_bend"]["frame_index"], 40)
        self.assertNotIn("upward_drive", {phase["key"] for phase in no_drive["phases"]})
        self.assertTrue(all(
            phase["start_frame"] <= phase["end_frame"] for phase in no_drive["phases"]
        ))

    def test_p_eye_product_gate_rejects_unanchored_preserved_track(self) -> None:
        preserved = {
            "status": "PRESERVED_A2_NO_STRONG_DIRECT_ANCHOR",
            "qualification": {"status": "AVAILABLE"},
            "strict_release_frame": 79,
        }
        applied = {
            "status": "V3_APPLIED",
            "qualification": {"status": "AVAILABLE"},
            "strict_release_frame": 45,
        }

        self.assertFalse(main.p_eye_v3_product_usable(preserved))
        self.assertTrue(main.p_eye_v3_product_usable(applied))
        self.assertFalse(main.p_eye_anchor_release_mismatch({"anchor": {"frame": 38}, "strict_release_frame": 40}))
        self.assertTrue(main.p_eye_anchor_release_mismatch({"anchor": {"frame": 38}, "strict_release_frame": 4}))
        self.assertTrue(main.p_eye_anchor_release_mismatch({"anchor": {"frame": 25}, "strict_release_frame": 53}))

    def test_p_eye_product_gate_accepts_only_fully_proven_opposite_arm_retry(self) -> None:
        retry = {
            "status": "V3_OPPOSITE_ARM_ACTION_RETRY",
            "qualification": {
                "status": "AVAILABLE",
                "reason": "opposite_arm_direct_top_exit_candidate",
                "direct_count": 3,
            },
            "strict_release_frame": 118,
            "release_epoch_frames": [115, 118],
            "trusted_flight_frames": [119, 120],
            "release_fallback": {
                "status": "OPPOSITE_ARM_ACTION_RETRY",
                "rejected_release_frame": 103,
                "selected_side": "right",
                "release_frame": 118,
            },
            "selection_detail": [{
                "status": "OPPOSITE_ARM_ACTION_RETRY",
                "rejected_release_frame": 103,
                "selected_side": "right",
                "release_frame": 118,
            }],
            "track": [
                {
                    "frame_index": frame,
                    "observation_type": "OBSERVED_MULTI_EYE",
                    "is_strong_anchor": True,
                }
                for frame in (119, 120)
            ],
        }

        self.assertTrue(main.p_eye_v3_product_usable(retry))
        for mutation in (
            lambda item: item["qualification"].update(status="WITHHELD"),
            lambda item: item.update(release_epoch_frames=[115, 117]),
            lambda item: item.update(trusted_flight_status="WITHHELD"),
            lambda item: item.update(release_fallback={}),
            lambda item: item.update(selection_detail=[]),
            lambda item: item["track"][0].update(is_strong_anchor=False),
        ):
            invalid = json.loads(json.dumps(retry))
            mutation(invalid)
            self.assertFalse(main.p_eye_v3_product_usable(invalid))

    def test_p_eye_product_gate_requires_continuous_preserved_baseline_flight(self) -> None:
        status = "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2"
        result = {
            "status": status,
            "qualification": {
                "status": "AVAILABLE", "reason": "direct_ball_and_shot_action_evidence_sufficient",
            },
            "strict_release_frame": 15, "release_epoch_frames": [14, 15],
            "trusted_flight_frames": [16, 25], "selection_detail": [{"status": status}],
            "track": [
                {"frame_index": frame, "observation_type": "OBSERVED_MULTI_EYE"}
                for frame in range(16, 26)
            ],
        }
        self.assertTrue(main.publish_p_eye_contract(result)["publishable"])
        for mutation in (
            lambda item: item["qualification"].update(status="WITHHELD"),
            lambda item: item.update(selection_detail=[]),
            lambda item: item.update(release_epoch_frames=[14, 16]),
            lambda item: item.update(trusted_flight_frames=[None, None]),
            lambda item: item["track"].pop(4),
            lambda item: item["track"][4].update(observation_type="INTERPOLATED"),
        ):
            invalid = json.loads(json.dumps(result))
            mutation(invalid)
            self.assertFalse(main.p_eye_v3_product_usable(invalid))

    def test_p_eye_product_gate_requires_matching_pose_event_retry_proof(self) -> None:
        detail = {
            "status": "POSE_EVENT_ACTION_RETRY", "selected_pose_frame": 32,
            "selected_side": "right", "release_frame": 29, "rejected_candidates": [],
        }
        result = {
            "status": "V3_POSE_EVENT_ACTION_RETRY",
            "qualification": {
                "status": "AVAILABLE", "reason": "direct_ball_and_shot_action_evidence_sufficient",
            },
            "strict_release_frame": 29, "release_epoch_frames": [27, 29],
            "trusted_flight_frames": [30, 40],
            "release_fallback": detail, "selection_detail": [detail],
        }
        self.assertTrue(main.publish_p_eye_contract(result)["publishable"])
        for mutation in (
            lambda item: item["qualification"].update(status="WITHHELD"),
            lambda item: item["qualification"].update(reason="missing_strict_release"),
            lambda item: item.update(release_epoch_frames=[27, 28]),
            lambda item: item.update(trusted_flight_frames=[29, 40]),
            lambda item: item.update(selection_detail=[]),
            lambda item: item["release_fallback"].update(selected_side=None),
        ):
            invalid = json.loads(json.dumps(result))
            mutation(invalid)
            self.assertFalse(main.p_eye_v3_product_usable(invalid))
        short_exit = json.loads(json.dumps(result))
        short_exit["qualification"].update(reason="pose_event_direct_top_exit_candidate", direct_count=3)
        short_exit["trusted_flight_frames"] = [30, 31]
        short_exit["track"] = [
            {"frame_index": frame, "observation_type": "OBSERVED_MULTI_EYE", "is_strong_anchor": True}
            for frame in (30, 31)
        ]
        self.assertTrue(main.p_eye_v3_product_usable(short_exit))
        short_exit["track"][0]["is_strong_anchor"] = False
        self.assertFalse(main.p_eye_v3_product_usable(short_exit))

    def test_p_eye_interval_keeps_event_gaps_without_claiming_exact_release(self) -> None:
        action = {
            "status": "AVAILABLE",
            "release_frame": 118,
            "deepest_knee_bend": {
                "frame_index": 90, "relative_to_release_ms": -1120, "angle_deg": 115.8,
            },
            "peak_knee_extension": {"frame_index": 93, "relative_to_release_ms": -1000},
            "peak_hip_extension": {"frame_index": 99, "relative_to_release_ms": -760},
            "peak_elbow_extension": {"frame_index": 115, "relative_to_release_ms": -120},
            "pelvis_apex": {"frame_index": 118, "relative_to_release_ms": 0},
            "knee_to_elbow_peak_ms": 880,
            "release_elbow_angle_deg": 170.9,
            "release_torso_lean_deg": 3.0,
            "release_height_body_heights": 1.309,
            "hand_ball_distance_body_heights_at_release": 0.249,
            "ball_lift_body_heights": 0.673,
            "loading_to_release_pelvis_sway_body_heights": 0.112,
            "loading_to_release_motion": {
                "knee_extension_deg": 62.8, "elbow_extension_deg": 165.1,
            },
            "loading_to_release_torso_lean_change_deg": 3.0,
            "follow_through_arm_evidence": {"window_ms": [120, 360]},
            "phases": [
                {"key": "upward_drive", "start_frame": 90, "end_frame": 117},
                {"key": "release", "start_frame": 118, "end_frame": 120},
            ],
            "coordination_v2": {
                "phases": [
                    {"key": "upward_drive", "start_frame": 90, "end_frame": 117},
                    {"key": "release", "start_frame": 118, "end_frame": 120},
                ],
                "timeline": [
                    {"key": "ball_rise_start", "frame_index": 90,
                     "relative_to_release_ms": -1120},
                    {"key": "release", "frame_index": 118,
                     "relative_to_release_ms": 0, "status": "MODEL_CONFIRMED_EVENT"},
                ],
                "metrics": {
                    "knee_to_elbow_peak_ms": 880,
                    "ball_rise_to_release_ms": 1120,
                },
            },
        }

        result = main.apply_p_eye_release_semantics(action, {
            "strict_release_frame": 118,
            "release_epoch_frames": [115, 118],
        }, 25.0)

        self.assertEqual(result["release_event_status"], "CONFIRMED_P_EYE_INTERVAL")
        self.assertEqual(result["release_epoch_frames"], [115, 118])
        self.assertEqual(result["release_uncertainty_frames"], 3)
        self.assertEqual(result["release_uncertainty_ms"], 120)
        self.assertEqual(result["release_reference_role"], "first_free_upper_bound")
        self.assertIsNone(result["deepest_knee_bend"]["relative_to_release_ms"])
        self.assertEqual(
            result["deepest_knee_bend"]["relative_to_release_ms_range"],
            [-1120, -1000],
        )
        self.assertEqual(
            result["peak_elbow_extension"]["relative_to_release_ms_range"],
            [-120, 0],
        )
        self.assertEqual(result["knee_to_elbow_peak_ms"], 880)
        self.assertEqual(result["phases"][0]["end_frame"], 114)
        self.assertEqual(result["phases"][1], {
            "key": "release", "start_frame": 115, "end_frame": 118,
        })
        self.assertEqual(
            result["coordination_v2"]["metrics"]["ball_rise_to_release_ms_range"],
            [1000, 1120],
        )
        self.assertIsNone(
            result["coordination_v2"]["metrics"]["ball_rise_to_release_ms"]
        )
        self.assertEqual(
            result["coordination_v2"]["metrics"]["knee_to_elbow_peak_ms"], 880
        )
        self.assertEqual(result["follow_through_arm_evidence"]["window_ms"], [120, 480])
        self.assertEqual(result["release_sample"]["role"], "first_free_upper_bound")
        self.assertFalse(result["release_sample"]["exact_release"])
        self.assertEqual(
            result["release_sample"]["measurements"]["release_height_body_heights"],
            1.309,
        )
        for key in (
            "release_elbow_angle_deg",
            "release_torso_lean_deg",
            "hand_ball_distance_body_heights_at_release",
            "release_height_body_heights",
            "ball_lift_body_heights",
            "loading_to_release_pelvis_sway_body_heights",
            "loading_to_release_motion",
            "loading_to_release_torso_lean_change_deg",
        ):
            self.assertIsNone(result[key])

        strict = main.apply_p_eye_release_semantics({
            "status": "AVAILABLE",
            "release_frame": 118,
            "deepest_knee_bend": {"frame_index": 90, "relative_to_release_ms": -1120},
            "release_height_body_heights": 1.2,
        }, {
            "strict_release_frame": 118,
            "release_epoch_frames": [118, 118],
        }, 25.0)
        self.assertEqual(strict["release_event_status"], "CONFIRMED_STRICT_P_EYE")
        self.assertEqual(strict["deepest_knee_bend"]["relative_to_release_ms"], -1120)
        self.assertEqual(strict["release_height_body_heights"], 1.2)

    def test_p_eye_interval_fusion_does_not_invent_exact_detector_agreement(self) -> None:
        interval = main.build_p_eye_release_fusion({
            "strict_release_frame": 118,
            "release_epoch_frames": [115, 118],
        }, 116)

        self.assertEqual(interval["status"], "ok")
        self.assertEqual(interval["evidence_scope"], "release_event_interval")
        self.assertEqual(interval["release_epoch_frames"], [115, 118])
        self.assertEqual(interval["agreement_level"], "interval_confirmed")
        self.assertIsNone(interval["detector_release_frame_index"])
        self.assertIsNone(interval["final_release_frame_index"])
        self.assertIn("release_frame_is_interval_upper_bound", interval["risk_flags"])
        measurement = main.publish_release_measurement(
            main.release_fusion_to_measurement(interval, None),
            {"status": "AVAILABLE", "supports_physical_timing": True},
            (115, 118),
        )
        self.assertEqual(measurement["status"], "INSUFFICIENT_DATA")
        self.assertEqual(measurement["release_event_status"], "AVAILABLE_INTERVAL")
        self.assertEqual(measurement["release_epoch_frames"], [115, 118])
        self.assertIsNone(measurement["release_frame"])
        self.assertFalse(measurement["publishable"])

        strict = main.build_p_eye_release_fusion({
            "strict_release_frame": 118,
            "release_epoch_frames": [118, 118],
        }, 118)
        self.assertEqual(strict["evidence_scope"], "strict_release_event")
        self.assertEqual(strict["agreement_level"], "exact_agreement")
        self.assertEqual(strict["final_release_frame_index"], 118)

    def test_weak_research_pose_uses_only_single_shooter_product_fallback(self) -> None:
        eye = {
            "strict_release_frame": 40,
            "pose_track": [
                {"frame_index": 30, "pose": {"confidence": [0.0] * 17}},
                {"frame_index": 70, "pose": {"confidence": [0.0] * 17}},
            ],
        }
        product_pose = {
            "competing_person_count": 1,
            "shooter_selection_confidence": 0.9,
            "metrics": {"visible_keypoints": 15},
            "keypoints": [{"name": "nose", "confidence": 0.9}],
        }
        with (
            patch.object(main, "read_frame", return_value=object()),
            patch.object(main, "detect_shooter_poses", return_value=[product_pose]),
        ):
            enriched = main.enrich_weak_p_eye_pose_track(Path("shot.mp4"), eye)

        self.assertEqual(enriched["pose_track"][0]["pose"], product_pose)
        self.assertEqual(enriched["pose_track"][1]["pose"]["confidence"], [0.0] * 17)
        self.assertEqual(enriched["product_pose_fallback"]["replaced_frame_count"], 1)

    def test_product_pose_keeps_the_same_shooter_when_a_bystander_becomes_larger(self) -> None:
        class Tensor:
            def __init__(self, values):
                self.values = main.np.asarray(values)

            def cpu(self):
                return self

            def tolist(self):
                return self.values.tolist()

        class Boxes:
            def __init__(self, boxes):
                self.xyxy = Tensor(boxes)

            def __len__(self):
                return len(self.xyxy.values)

        class Result:
            def __init__(self, boxes):
                points = []
                confidence = []
                for x1, y1, x2, y2 in boxes:
                    cx = (x1 + x2) / 2
                    points.append([
                        [cx, y1 + min(15 + index * 10, y2 - y1 - 2)]
                        for index in range(17)
                    ])
                    confidence.append([0.9] * 17)
                self.boxes = Boxes(boxes)
                self.keypoints = SimpleNamespace(xy=Tensor(points), conf=Tensor(confidence))

        class PoseModel:
            @staticmethod
            def predict(*_args, **_kwargs):
                return [
                    Result([[0, 0, 100, 200], [300, 0, 380, 160]]),
                    Result([[5, 0, 105, 200], [150, -10, 350, 290]]),
                ]

        with patch.object(main, "get_pose_model", return_value=PoseModel()):
            poses = main.detect_shooter_poses([object(), object()])

        self.assertEqual([pose["bbox_xyxy"][0] for pose in poses], [0, 5])
        self.assertEqual(poses[0]["shooter_track_id"], poses[1]["shooter_track_id"])
        self.assertEqual(poses[1]["competing_person_count"], 2)
        self.assertFalse(poses[1]["identity_break"])

    def test_product_pose_anchors_on_raised_release_arm_not_largest_bystander(self) -> None:
        def candidate(box, wrists_up):
            x1, y1, x2, y2 = box
            points = [[(x1 + x2) / 2, y1 + 0.45 * (y2 - y1)] for _ in range(17)]
            for index in (5, 6):
                points[index] = [(x1 + x2) / 2, y1 + 0.35 * (y2 - y1)]
            for index in (9, 10):
                points[index] = [
                    (x1 + x2) / 2,
                    y1 + (0.15 if wrists_up else 0.70) * (y2 - y1),
                ]
            return {
                "bbox": list(box), "keypoints": points,
                "confidence": [0.9] * 17, "visible_keypoints": 17, "person_count": 2,
            }

        candidates = {
            frame: [
                candidate([245, 300, 335, 565], False),
                candidate([860, 230, 945, 485], True),
            ]
            for frame in (0, 5, 10)
        }

        poses = main.select_product_shooter_poses(candidates, [0, 5, 10], release_frame=5)

        self.assertEqual([poses[frame]["bbox_xyxy"][0] for frame in (0, 5, 10)], [860, 860, 860])
        self.assertTrue(all(pose["selection"] == "release_anchored_temporal_shooter_continuity" for pose in poses.values()))

        ambiguous = {
            frame: [candidate([245, 300, 335, 565], False), candidate([860, 230, 945, 485], False)]
            for frame in (0, 5, 10)
        }
        self.assertEqual(main.select_product_shooter_poses(ambiguous, [0, 5, 10], 5), {})

    def test_transient_raised_hoop_pose_cannot_anchor_a_persistent_shooter(self) -> None:
        def candidate(box, raised):
            x, y, right, bottom = box
            points = [[x + 10, y + 25] for _ in range(17)]
            for index in (5, 6):
                points[index][1] = y + 40
            for index in (9, 10):
                points[index][1] = y + 40 - raised
            return {"bbox": box, "keypoints": points, "confidence": [.9] * 17,
                    "visible_keypoints": 17, "person_count": 2}

        shooter = candidate([440, 190, 488, 330], 12)
        false_hoop = candidate([135, 86, 203, 175], 35)
        candidates = {i: [shooter] + ([false_hoop] if 83 <= i <= 89 else [])
                      for i in range(65, 105)}
        selected = main.select_product_shooter_poses(candidates, list(candidates), 84)
        self.assertEqual(selected[84]["bbox_xyxy"], shooter["bbox"])
        self.assertTrue(all(p["bbox_xyxy"][0] > 400 for p in selected.values()))

    def test_background_motion_distinguishes_pan_from_static_camera(self) -> None:
        random = np.random.default_rng(22)
        image = random.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        evidence = SimpleNamespace(frames=[])
        for shift, expected in [(0, "STABLE"), (10, "MOVING")]:
            shifted = cv2.warpAffine(image, np.float32([[1, 0, shift], [0, 1, 0]]), (320, 240))
            with patch.object(main, "read_frame", side_effect=lambda _p, n: image if n == 5 else shifted):
                result = main.assess_camera_motion(Path("test.mp4"), {"frame_count": 30},
                                                  {"release_frame": 5}, evidence)
            self.assertEqual(result["status"], expected)
        with patch.object(main, "read_frame", return_value=np.zeros_like(image)):
            result = main.assess_camera_motion(Path("test.mp4"), {"frame_count": 30},
                                              {"release_frame": 5}, evidence)
        self.assertEqual(result["status"], "UNKNOWN")

    def test_high_hand_preparation_is_body_observation_without_ball_force_claim(self) -> None:
        track = []
        for frame in range(45):
            knee = 160 if frame < 10 else 120 if frame < 20 else min(175, 120 + (frame - 20) * 4)
            points = [{"name": name, "x": x, "y": y, "confidence": .95} for name,x,y in [
                ("nose",20,10),("left_shoulder",15,40),("right_shoulder",25,40),
                ("left_elbow",15,35),("left_wrist",15,25 if frame >= 8 else 60),
                ("right_wrist",25,25 if frame >= 8 else 60),
                ("left_hip",15,70),("right_hip",25,70),("left_ankle",15,110),("right_ankle",25,110)]]
            track.append({"frame_index":frame,"pose":{"keypoints":points,"metrics":{
                "shooting_side":"left","min_knee_angle":knee,"shooting_elbow_angle":120,"torso_lean_deg":2}}})
        with patch.object(main,"product_pose",side_effect=lambda p:p):
            action=main.analyze_action_sequence({"strict_release_frame":30,"pose_track":track,"track":[]},30.,480.)
        observed=action["high_hand_preparation"]
        self.assertEqual(observed["status"],"OBSERVED")
        self.assertGreaterEqual(observed["sample_count"],6)
        self.assertIn("not_ball_release",observed["basis"])
        self.assertNotIn("force",observed)
        phase_labels = {phase["key"]: phase["label"] for phase in action["phases"]}
        self.assertEqual(phase_labels["loading"], "下蹲")
        self.assertEqual(phase_labels["upward_drive"], "起身")

    def test_pose_identity_reacquisition_and_ambiguity_are_withheld(self) -> None:
        self.assertEqual(
            main.pose_identity_jump([
                {"frame_index": 20, "pose_identity_break": True},
            ], 10, 30)["basis"],
            "tracker_reacquired",
        )
        self.assertEqual(
            main.pose_identity_jump([
                {"frame_index": 20, "pose_identity_ambiguous": True},
            ], 10, 30)["basis"],
            "ambiguous_shooter",
        )

    def test_long_hand_hold_needs_continuous_ball_and_shooter(self) -> None:
        eye = {
            "anchor": {"frame": 20}, "strict_release_frame": 43,
            "release_epoch_frames": [42, 43],
            "track": [
                {"frame_index": frame, "observation_type": "OBSERVED_MULTI_EYE",
                 "center_x_px": float(frame), "center_y_px": 100.0,
                 "apparent_short_side_px": 15.0,
                 "is_strong_anchor": frame in (20, 43)}
                for frame in range(20, 44)
            ],
            "pose_track": [
                {"frame_index": frame, "pose": {"shooter_track_id": 1,
                                                "identity_break": False}}
                for frame in range(20, 44)
            ],
        }
        self.assertFalse(main.p_eye_anchor_release_mismatch(eye, 44))
        self.assertTrue(main.p_eye_anchor_release_mismatch(eye, None))
        eye["release_epoch_frames"] = [9, 43]
        self.assertTrue(main.p_eye_anchor_release_mismatch(eye, 44))
        self.assertTrue(main.p_eye_anchor_release_mismatch(eye, 44, 42))
        self.assertFalse(main.p_eye_anchor_release_mismatch(eye, 44, 43))
        eye["release_epoch_frames"] = [42, 43]
        eye["pose_track"][12]["pose"]["identity_break"] = True
        self.assertTrue(main.p_eye_anchor_release_mismatch(eye, 44))
        eye["pose_track"][12]["pose"]["identity_break"] = False
        eye["track"][12]["center_x_px"] = 500.0
        self.assertTrue(main.p_eye_anchor_release_mismatch(eye, 44))

    def test_late_reverse_anchor_needs_complete_hand_link_proof(self) -> None:
        eye = {
            "anchor": {"frame": 42, "source": "late_strong_reverse_correspondence"},
            "strict_release_frame": 11,
            "release_epoch_frames": [10, 11],
            "qualification": {
                "direct_flight_count": 20,
                "direct_multi_eye_fraction": 0.9,
                "flight_span_diameters": 16.5,
            },
            "release_fallback": {
                "status": "LATE_STRONG_BALL_REVERSE_CORRESPONDENCE",
                "release_frame": 11,
                "anchor_frame": 42,
            },
            "selection_detail": [{
                "status": "LATE_STRONG_BALL_REVERSE_CORRESPONDENCE",
                "contact_frame": 10,
                "release_frame": 11,
            }],
            "track": [
                {"frame_index": 10, "observation_type": "OBSERVED_MULTI_EYE"},
                {"frame_index": 42, "is_strong_anchor": True},
            ],
        }

        self.assertFalse(main.p_eye_anchor_release_mismatch(eye, 16))
        eye["qualification"]["direct_flight_count"] = 11
        self.assertTrue(main.p_eye_anchor_release_mismatch(eye, 16))

    def test_pre_release_ball_identity_needs_repeated_large_jumps(self) -> None:
        eye = {"strict_release_frame": 25, "track": [
            {"frame_index": frame, "observation_type": "OBSERVED_MULTI_EYE",
             "center_x_px": x, "center_y_px": 100.0,
             "apparent_short_side_px": 10.0}
            for frame, x in ((20, 0.0), (21, 65.0), (22, 130.0), (25, 150.0))
        ]}
        self.assertTrue(main.p_eye_pre_release_identity_discontinuity(eye))
        eye["track"][2]["center_x_px"] = 75.0
        self.assertFalse(main.p_eye_pre_release_identity_discontinuity(eye))

    def test_pose_identity_jump_requires_position_and_scale_change(self) -> None:
        stable = [
            {"frame_index": 23, "pelvis_x_px": 607.0, "body_height_px": 68.0},
            {"frame_index": 24, "pelvis_x_px": 634.0, "body_height_px": 102.0},
        ]
        self.assertEqual(main.pose_identity_jump(stable, 23, 24)["status"], "UNSTABLE")
        stable[1]["body_height_px"] = 69.0
        self.assertIsNone(main.pose_identity_jump(stable, 23, 24))
        stable[1]["pelvis_x_px"] = 1012.0
        self.assertEqual(main.pose_identity_jump(stable, 23, 24)["basis"], "one_frame_pelvis_jump")

    def test_complete_action_after_early_pose_jump_uses_new_segment(self) -> None:
        rows = []
        for frame in range(11, 42):
            pelvis_x = 280.0 if frame <= 17 else 140.0
            knee = 175.0 - max(0, min(frame - 23, 10)) * 5.5
            if frame > 33:
                knee = 120.0 + (frame - 33) * 6.0
            rows.append({
                "frame_index": frame,
                "pelvis_x_px": pelvis_x,
                "body_height_px": 120.0,
                "knee_angle_deg": knee,
            })

        segment = main.complete_post_jump_action_segment(rows, 41, 30.0)
        self.assertEqual(segment["start_frame"], 18)
        for row in rows:
            row["pelvis_x_px"] = 140.0
        rows[24]["pelvis_x_px"] = 500.0
        self.assertIsNone(main.complete_post_jump_action_segment(rows, 41, 30.0))

    def test_late_ball_needs_more_than_small_body_rise(self) -> None:
        pose_track = []
        ball_track = []
        pelvis_by_frame = {}
        for frame in range(20, 51):
            rise = min(max(frame - 30, 0) * 0.8, 10.0)
            pelvis_y = 70.0 - rise
            pelvis_by_frame[frame] = pelvis_y
            pose_track.append({"frame_index": frame, "pose": {
                "metrics": {
                    "shooting_side": "left",
                    "shooting_elbow_angle": 120.0,
                    "min_knee_angle": 130.0 + abs(frame - 30) * 3.0,
                    "torso_lean_deg": 0.0,
                },
                "keypoints": [
                    {"name": "nose", "x": 20.0, "y": 10.0, "confidence": 0.9},
                    {"name": "left_shoulder", "x": 20.0, "y": 40.0 - rise, "confidence": 0.9},
                    {"name": "right_shoulder", "x": 30.0, "y": 40.0 - rise, "confidence": 0.9},
                    {"name": "left_wrist", "x": 20.0, "y": 50.0 - rise, "confidence": 0.9},
                    {"name": "right_wrist", "x": 30.0, "y": 50.0 - rise, "confidence": 0.9},
                    {"name": "left_hip", "x": 20.0, "y": pelvis_y, "confidence": 0.9},
                    {"name": "right_hip", "x": 30.0, "y": pelvis_y, "confidence": 0.9},
                    {"name": "left_ankle", "x": 20.0, "y": 110.0, "confidence": 0.9},
                    {"name": "right_ankle", "x": 30.0, "y": 110.0, "confidence": 0.9},
                ],
            }})
            ball_track.append({
                "frame_index": frame,
                "center_x_px": 25.0,
                "center_y_px": pelvis_y - 20.0 - max(frame - 36, 0) * 4.0,
                "observation_type": "OBSERVED_TEST",
            })
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            action = main.analyze_action_sequence({
                "strict_release_frame": 45,
                "pose_track": pose_track,
                "track": ball_track,
            }, 30.0)
        self.assertEqual(action["late_ball_lift_sequence"]["status"], "OBSERVED")

        delayed_above_shoulder = [
            {
                **row,
                "center_y_px": pelvis_by_frame[row["frame_index"]]
                - 40.0 - max(row["frame_index"] - 37, 0) * 4.0,
            }
            for row in ball_track
        ]
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            far_action = main.analyze_action_sequence({
                "strict_release_frame": 45,
                "pose_track": pose_track,
                "track": delayed_above_shoulder,
            }, 30.0, 800.0)
        self.assertEqual(far_action["late_ball_lift_sequence"]["status"], "WITHHELD")
        self.assertEqual(far_action["subject_height_frame_fraction"], 0.125)

    def test_late_ball_requires_continuous_ball_lift(self) -> None:
        smooth = [
            {"frame_index": frame, "ball_x_px": 20.0, "ball_y_px": 60.0 - frame * 12.0}
            for frame in range(4)
        ]
        switched_ball = [dict(row) for row in smooth]
        switched_ball[2]["ball_y_px"] = 0.0
        missing_frame = [smooth[0], smooth[2], smooth[3]]

        self.assertTrue(main._coherent_ball_lift(smooth, 100.0))
        self.assertFalse(main._coherent_ball_lift(switched_ball, 100.0))
        self.assertFalse(main._coherent_ball_lift(missing_frame, 100.0))

    def test_action_sequence_flags_ball_raised_before_lower_body_loading(self) -> None:
        pose_track = []
        ball_track = []
        for frame_index in range(14, 60):
            if frame_index <= 24:
                knee = 180.0
                ball_y = 60.0 - (frame_index - 14) * 4.0
            elif frame_index <= 36:
                knee = {25: 179.0, 26: 178.0}.get(
                    frame_index, 176.0 - (frame_index - 27) * (40.0 / 9.0)
                )
                ball_y = 20.0 + (frame_index - 24) * (20.0 / 12.0)
            else:
                knee = min(180.0, 136.0 + (frame_index - 36) * 5.0)
                ball_y = 40.0 - (frame_index - 36) * 4.0
            pose_track.append({"frame_index": frame_index, "pose": {
                "metrics": {
                    "shooting_side": "left",
                    "shooting_elbow_angle": 120.0,
                    "min_knee_angle": knee,
                    "torso_lean_deg": 8.0,
                },
                "keypoints": [
                    {"name": "nose", "x": 10.0, "y": 10.0, "confidence": 0.9},
                    {"name": "left_shoulder", "x": 20.0, "y": 40.0, "confidence": 0.9},
                    {"name": "right_shoulder", "x": 30.0, "y": 40.0, "confidence": 0.9},
                    {"name": "left_elbow", "x": 25.0, "y": 35.0, "confidence": 0.9},
                    {"name": "left_wrist", "x": 20.0, "y": 30.0, "confidence": 0.9},
                    {"name": "right_wrist", "x": 30.0, "y": 30.0, "confidence": 0.9},
                    {"name": "left_hip", "x": 10.0, "y": 70.0, "confidence": 0.9},
                    {"name": "right_hip", "x": 20.0, "y": 70.0, "confidence": 0.9},
                    {"name": "left_ankle", "x": 10.0, "y": 110.0, "confidence": 0.9},
                    {"name": "right_ankle", "x": 20.0, "y": 110.0, "confidence": 0.9},
                ],
            }})
            ball_track.append({
                "frame_index": frame_index,
                "center_x_px": 25.0,
                "center_y_px": ball_y,
                "observation_type": "OBSERVED_TEST",
            })
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            action = main.analyze_action_sequence({
                "strict_release_frame": 44,
                "pose_track": pose_track,
                "track": ball_track,
            }, 30.0)

        sequence = action["ball_loading_sequence"]
        self.assertEqual(sequence["status"], "FLAGGED")
        self.assertEqual(sequence["classification"], "early_ball_set_then_dip")
        self.assertEqual(sequence["early_lift"]["start_frame"], 14)
        self.assertEqual(sequence["early_lift"]["end_frame"], 24)
        self.assertEqual(sequence["continued_loading"]["start_frame"], 25)
        self.assertEqual(sequence["continued_loading"]["end_frame"], 36)
        backward_track = [
            dict(item, center_y_px=20.0 if item["frame_index"] <= 18 else 40.0)
            for item in ball_track
        ]
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            backward_action = main.analyze_action_sequence({
                "strict_release_frame": 44,
                "pose_track": pose_track,
                "track": backward_track,
            }, 30.0)
        self.assertNotEqual(backward_action["ball_loading_sequence"]["status"], "FLAGGED")
        low_ball_track = [dict(item, center_y_px=item["center_y_px"] + 50.0)
                          for item in ball_track]
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            low_ball_action = main.analyze_action_sequence({
                "strict_release_frame": 44,
                "pose_track": pose_track,
                "track": low_ball_track,
            }, 30.0)
        self.assertIsNone(low_ball_action["ball_loading_sequence"])
        self.assertEqual(action["early_hand_set_sequence"]["status"], "FLAGGED")
        self.assertEqual(
            action["early_hand_set_sequence"]["classification"],
            "hands_high_before_continued_dip",
        )
        late_high_pose_track = json.loads(json.dumps(pose_track))
        for row in late_high_pose_track:
            if row["frame_index"] >= 31:
                continue
            for point in row["pose"]["keypoints"]:
                if point["name"] in {"left_wrist", "right_wrist"}:
                    point["y"] = 50.0
        with patch.object(main, "product_pose", side_effect=lambda pose: pose):
            late_high = main.analyze_action_sequence({
                "strict_release_frame": 44,
                "pose_track": late_high_pose_track,
                "track": ball_track,
            }, 30.0, 480.0)
            distant_late_high = main.analyze_action_sequence({
                "strict_release_frame": 44,
                "pose_track": late_high_pose_track,
                "track": ball_track,
            }, 30.0, 800.0)
        self.assertEqual(late_high["early_hand_set_sequence"]["status"], "FLAGGED")
        self.assertEqual(distant_late_high["early_hand_set_sequence"]["status"], "WITHHELD")

    def test_product_eye_updates_release_keyframe_before_metrics(self) -> None:
        frames = [{
            "key": "release",
            "frame_index": 7,
            "time": 7 / 30,
            "pose": None,
            "dataUrl": "old",
        }]
        result = {
            "strict_release_frame": 5,
            "qualification": {"mean_raw_confidence": 0.8},
            "pose_track": [],
            "track": [],
        }
        with (
            patch.object(main, "read_frame", return_value=object()),
            patch.object(main, "draw_pose", side_effect=lambda frame, pose: frame),
            patch.object(main, "draw_p_eye_ball", side_effect=lambda frame, item: frame),
            patch.object(main, "encode_jpeg", return_value="new"),
        ):
            main.apply_p_eye_to_keyframes(Path("clip.mp4"), frames, result, 30.0)

        self.assertEqual(frames[0]["frame_index"], 5)
        self.assertEqual(frames[0]["selection_method"], "p_eye_strict_release")
        self.assertEqual(frames[0]["dataUrl"], "new")

    def test_product_eye_replaces_display_pose_and_selected_ball(self) -> None:
        pose = {
            "keypoints": [[float(index), float(index + 1)] for index in range(17)],
            "temporal_reliability": [0.9] * 17,
            "correction_status": "corrected",
        }
        evidence = DenseBallObservationEvidence(
            status="ok",
            total_frame_count=1,
            scanned_frame_count=1,
            frames=[DenseBallFrameObservation(
                frame_index=7,
                timestamp=0.23,
                timestamp_source="fps_fallback",
                image_data_url="data:image/jpeg;base64,test",
            )],
        )
        result = {
            "pose_track": [{"frame_index": 7, "pose": pose}],
            "track": [{
                "frame_index": 7,
                "observation_type": "OBSERVED_MULTI_EYE",
                "bbox_xyxy": None,
                "center_x_px": 20,
                "center_y_px": 30,
                "apparent_short_side_px": 20,
                "raw_confidence": 0.8,
            }],
        }

        updated = main.apply_p_eye_v3_to_dense(evidence, result)

        frame = updated.frames[0]
        self.assertEqual(frame.bbox, [10, 20, 30, 40])
        self.assertEqual(frame.pose["model"], "RTMPose-m Body7 256x192")
        self.assertEqual(frame.pose["keypoints"][9]["confidence"], 0.9)
        self.assertEqual(updated.unique_selected_observation_count, 1)
        self.assertEqual(updated.missing_frame_count, 0)

    def test_product_eye_keeps_supported_continuation_display_only(self) -> None:
        evidence = DenseBallObservationEvidence(
            status="ok",
            total_frame_count=1,
            scanned_frame_count=1,
            frames=[DenseBallFrameObservation(
                frame_index=8,
                timestamp=8 / 30,
                timestamp_source="fps_fallback",
                image_data_url="data:image/jpeg;base64,test",
            )],
        )
        result = {
            "pose_track": [],
            "track": [],
            "supported_display_track": [{
                "frame_index": 8,
                "observation_type": "DISPLAY_SUPPORTED_LOW_EVIDENCE",
                "bbox_xyxy": [10, 20, 30, 40],
                "center_x_px": 20,
                "center_y_px": 30,
            }],
        }

        updated = main.apply_p_eye_v3_to_dense(evidence, result)

        frame = updated.frames[0]
        self.assertIsNone(frame.selected_ball_observation)
        self.assertEqual(frame.display_ball_estimate["source"], "model_supported_continuation")
        self.assertEqual(frame.display_ball_estimate["evidence_tier"], "SUPPORTED_LOW_EVIDENCE")
        self.assertEqual(updated.unique_selected_observation_count, 0)
        self.assertEqual(updated.missing_frame_count, 1)

    def _response(
        self,
        evidence: dict,
        detector_enabled: bool = True,
        track_evidence: BallTrackEvidence | None = None,
        metric_result: MetricFlightResult | None = None,
        release_selection_method: str = "test",
        eye_runner=None,
    ) -> dict:
        frame_indices = {
            key: {
                "frame_index": index,
                "selection_method": "test",
                "confidence": None,
                "evidence": None,
            }
            for index, key in enumerate(main.FRAME_KEYS)
        }
        frame_indices["release"]["frame_index"] = 42
        frame_indices["release"]["selection_method"] = release_selection_method
        track_evidence = track_evidence or BallTrackEvidence(
            status="ok",
            start_frame=39,
            end_frame=57,
            fps=30,
            requested_frame_count=19,
            observed_frame_count=19,
            detection_frame_count=12,
            missing_frame_count=7,
            actual_timestamps=[1.3, 1.3333],
        )
        dense_evidence = DenseBallObservationEvidence(
            status="ok",
            total_frame_count=90,
            scanned_frame_count=90,
        )

        with (
            patch.object(main, "video_metadata", return_value={"fps": 30, "frame_count": 90}),
            patch.object(main, "assess_video_timing_quality", return_value={
                "status": "AVAILABLE", "supports_physical_timing": True,
            }),
            patch.object(main, "candidate_frame_indices", return_value=frame_indices),
            patch.object(main, "read_frame", return_value=object()),
            patch.object(main, "detect_frame", return_value=[]),
            patch.object(main, "detect_pose", return_value=None),
            patch.object(main, "draw_detections", side_effect=lambda frame, _: frame),
            patch.object(main, "draw_pose", side_effect=lambda frame, _: frame),
            patch.object(main, "encode_jpeg", return_value="data:image/jpeg;base64,test"),
            patch.object(main, "estimate_camera_view", return_value=None),
            patch.object(main, "quality_checks_v2", return_value=[]),
            patch.object(main, "summarize_metrics_v2", return_value=[]),
            patch.object(main, "release_ball_detector_enabled", return_value=detector_enabled),
            patch.object(main, "p_eye_v3_enabled", return_value=eye_runner is not None),
            patch.object(main, "run_p_eye_v3", side_effect=eye_runner) if eye_runner else nullcontext(),
            patch.object(main, "build_release_ball_evidence", return_value=evidence),
            patch.object(main, "build_dense_ball_observations", return_value=dense_evidence),
            patch.object(main, "dense_observations_to_ball_track", return_value=track_evidence),
            (
                patch(
                    "backend.near_side_metric_flight.estimate_near_side_metric_flight",
                    return_value=metric_result,
                )
                if metric_result
                else nullcontext()
            ),
        ):
            response = TestClient(main.app).post(
                "/api/analyze",
                files={"file": ("shot.mp4", b"test-video", "video/mp4")},
            )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_eye_wait_runs_outside_the_web_event_loop(self) -> None:
        threads = {}

        def eye(*args):
            threads["eye"] = threading.get_ident()
            return {"status": "V3_DISABLED"}

        with patch.object(main, "build_product_action_sequence", side_effect=lambda *args: (
            DenseBallObservationEvidence("ok", 90, 0), {"status": "INSUFFICIENT_DATA"},
        )), patch.object(main, "release_cached_inference_models"):
            original_save = main.save_uploaded_video

            async def save(*args):
                threads["event_loop"] = threading.get_ident()
                return await original_save(*args)

            with patch.object(main, "save_uploaded_video", side_effect=save):
                self._response({"status": "disabled_by_configuration", "best_frame": None}, eye_runner=eye)
        self.assertNotEqual(threads["eye"], threads["event_loop"])

    def test_release_measurement_preserves_fusion_and_serializes_nulls(self) -> None:
        report = self._response(
            {
                "status": "ok",
                "best_frame": {"frame_index": 43},
            }
        )

        self.assertIn("release_fusion", report)
        self.assertEqual(
            report["analysis_provenance"]["report_schema_version"],
            main.ANALYSIS_SCHEMA_VERSION,
        )
        self.assertEqual(len(report["analysis_provenance"]["source_fingerprint"]), 12)
        self.assertEqual(
            report["analysis_provenance"]["coordination_analysis_version"],
            main.COORDINATION_ANALYSIS_VERSION,
        )
        self.assertEqual(report["analysis_provenance"]["pose_model"], "yolo11n-pose.pt")
        self.assertTrue(report["analysis_provenance"]["release_ball_detector_requested"])
        measurement = report["release_measurement"]
        self.assertEqual(measurement["status"], "INSUFFICIENT_DATA")
        self.assertEqual(measurement["release_frame"], 42)
        self.assertEqual(
            measurement["release_frame"],
            report["release_fusion"]["pose_release_frame_index"],
        )
        self.assertIsNone(measurement["release_state"])
        self.assertIsNone(measurement["release_time"])
        self.assertIsNone(measurement["trusted_flight"])
        self.assertIsNone(measurement["evidence"]["fit_rms_cm"])
        self.assertIsNone(measurement["evidence"]["release_epoch_uncertainty_ms"])
        self.assertEqual(measurement["evidence"]["fps"], 30)
        self.assertEqual(measurement["evidence"]["missing_observations"], 7)
        self.assertEqual(report["ball_track_evidence"]["detection_frame_count"], 12)
        self.assertEqual(report["dense_ball_observations"]["scanned_frame_count"], 90)

    def test_insufficient_and_unreliable_statuses_survive_api_serialization(self) -> None:
        for evidence, expected_status in (
            ({"status": "no_detection", "best_frame": None}, "INSUFFICIENT_DATA"),
            ({"status": "model_missing", "best_frame": None}, "UNRELIABLE"),
        ):
            with self.subTest(expected_status=expected_status):
                report = self._response(evidence)
                measurement = report["release_measurement"]
                self.assertEqual(measurement["status"], expected_status)
                self.assertIsNone(measurement["release_state"])

    def test_unverified_release_withholds_action_diagnosis(self) -> None:
        action = {
            "status": "AVAILABLE",
            "release_frame": 42,
            "phases": [{"key": "release"}],
            "coordination_v2": {"status": "AVAILABLE", "primary_issue": {"code": "wrong"}},
        }
        dense = DenseBallObservationEvidence("ok", 90, 0)
        with patch.object(
            main, "build_product_action_sequence", return_value=(dense, action)
        ):
            report = self._response({"status": "ok", "best_frame": {"frame_index": 43}})

        gated = report["action_sequence"]
        self.assertEqual(gated["release_event_status"], "UNVERIFIED_FALLBACK")
        self.assertEqual(gated["phases"], [])
        self.assertEqual(gated["coordination_v2"]["status"], "PARTIAL_EVIDENCE")
        self.assertEqual(
            gated["coordination_v2"]["primary_issue"]["code"],
            "release_event_unverified",
        )

    def test_strict_local_recovery_supersedes_ratio_fallback(self) -> None:
        action = {
            "status": "AVAILABLE",
            "release_frame": 45,
            "release_event_status": "RECOVERED_STRICT_LOCAL_FLIGHT",
            "phases": [{"key": "release"}],
            "coordination_v2": {"status": "AVAILABLE"},
            "release_recovery": {
                "release_frame": 45,
                "pose_release_frame": 42,
                "source": "dense_hand_linked_direct_separation",
            },
        }
        dense = DenseBallObservationEvidence("ok", 90, 0)
        with patch.object(main, "build_product_action_sequence", return_value=(dense, action)):
            report = self._response(
                {"status": "ok", "best_frame": {"frame_index": 45}},
                release_selection_method="fallback_ratio",
            )

        self.assertEqual(report["release_fusion"]["status"], "ok")
        self.assertEqual(
            report["release_fusion"]["final_source"],
            "dense_hand_linked_direct_separation",
        )
        self.assertEqual(
            report["action_sequence"]["release_event_status"],
            "RECOVERED_STRICT_LOCAL_FLIGHT",
        )

    def test_ratio_fallback_remains_a_reference_frame_without_strict_recovery(self) -> None:
        action = {
            "status": "AVAILABLE",
            "release_frame": 42,
            "phases": [{"key": "release"}],
            "coordination_v2": {"status": "AVAILABLE"},
        }
        dense = DenseBallObservationEvidence("ok", 90, 0)
        with patch.object(main, "build_product_action_sequence", return_value=(dense, action)):
            report = self._response(
                {"status": "ok", "best_frame": {"frame_index": 42}},
                release_selection_method="fallback_ratio",
            )

        self.assertEqual(report["action_sequence"]["release_event_status"], "UNVERIFIED_FALLBACK")
        self.assertEqual(report["release_fusion"]["status"], "insufficient_data")
        self.assertEqual(report["release_fusion"]["final_source"], "fallback_reference_frame")
        self.assertEqual(report["release_fusion"]["evidence_scope"], "reference_frame_only")
        self.assertNotEqual(report["release_measurement"]["status"], "AVAILABLE")

    def test_detector_disabled_keeps_the_base_analysis_pipeline(self) -> None:
        report = self._response({"status": "disabled_by_configuration", "best_frame": None}, detector_enabled=False)

        self.assertIsNotNone(report["ball_track_evidence"])
        self.assertIsNotNone(report["dense_ball_observations"])
        self.assertIn("release_ball_evidence", report)
        self.assertIn("release_fusion", report)
        measurement = report["release_measurement"]
        self.assertIn(measurement["status"], {"INSUFFICIENT_DATA", "UNRELIABLE"})
        self.assertEqual(measurement["release_frame"], 42)
        self.assertEqual(measurement["source"], "pose_release")
        self.assertIsNone(measurement["release_state"])

    def test_continuous_track_preserves_missing_and_multiple_detections(self) -> None:
        detections = {
            5: [],
            6: [
                {"bbox": [1, 2, 5, 6], "confidence": 0.8, "source": "release_ball_yolo"},
                {"bbox": [10, 12, 14, 16], "confidence": 0.7, "source": "release_ball_yolo"},
            ],
            7: [{"bbox": [2, 4, 6, 8], "confidence": 0.9, "source": "release_ball_yolo"}],
            8: [],
            9: [],
        }
        with (
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(main, "read_frame", side_effect=lambda _, index: index),
            patch.object(main, "release_ball_detections", side_effect=lambda frame, _: detections[frame]),
        ):
            evidence = main.build_ball_track_evidence(
                "test.mp4",
                {"fps": 10, "frame_count": 10},
                8,
            )

        self.assertEqual((evidence.start_frame, evidence.end_frame), (5, 9))
        self.assertEqual(evidence.requested_frame_count, 5)
        self.assertEqual(evidence.observed_frame_count, 5)
        self.assertEqual(evidence.detection_frame_count, 2)
        self.assertEqual(evidence.missing_frame_count, 3)
        self.assertEqual(evidence.actual_timestamps, [0.5, 0.6, 0.7, 0.8, 0.9])
        self.assertEqual(evidence.frames[0].status, "no_detection")
        self.assertEqual(evidence.frames[1].status, "multiple_detections")
        self.assertEqual(len(evidence.frames[1].detections), 2)
        self.assertEqual(evidence.frames[2].bbox, [2, 4, 6, 8])
        self.assertIn("collection_truncated_at_video_end", evidence.warnings)

    def test_v2_release_measurement_is_serialized_by_analysis_api(self) -> None:
        detection = BallTrackDetection(
            bbox=[10, 20, 30, 40],
            center_x_px=20,
            center_y_px=30,
            confidence=0.9,
            source="release_ball_yolo",
        )
        track = BallTrackEvidence(
            status="ok",
            fps=30,
            frames=[
                BallTrackFrameEvidence(
                    frame_index=43,
                    time_s=1.433,
                    detections=[detection],
                    status="ok",
                )
            ],
            requested_frame_count=16,
            observed_frame_count=16,
            detection_frame_count=14,
            missing_frame_count=2,
        )
        metric = MetricFlightResult(
            available=True,
            qualified=True,
            qualification="HIGH",
            trusted_start_frame=43,
            trusted_end_frame=56,
            trusted_start_time_s=1.433,
            trusted_end_time_s=1.866,
            observation_count=14,
            temporal_span_s=0.433,
            release_epoch=ReleaseEpochInterval(
                lower_time_s=1.40,
                upper_time_s=1.433,
                representative_time_s=1.4165,
                lower_frame=42,
                upper_frame=43,
                reason="test interval",
            ),
            speed_mps=7.9,
            elevation_angle_deg=51.2,
            speed_interval_mps=(7.6, 8.2),
            elevation_interval_deg=(49.8, 52.6),
            reasons=["qualified test track"],
            quality_flags=["near_side_pseudo_metric"],
            uncertainty_sources=["release_epoch_interval"],
            timestamp_source="pts",
        )

        report = self._response(
            {"status": "ok", "best_frame": {"frame_index": 43}},
            track_evidence=track,
            metric_result=metric,
        )
        measurement = report["release_measurement"]
        self.assertEqual(measurement["release_event_status"], "INSUFFICIENT_DATA")
        self.assertEqual(measurement["status"], "UNRELIABLE")
        self.assertFalse(measurement["publishable"])
        self.assertEqual(measurement["trusted_flight"]["point_count"], 14)
        self.assertEqual(measurement["release_state"]["qualification"], "HIGH")
        self.assertEqual(measurement["release_state"]["speed_mps"], 7.9)
        self.assertEqual(measurement["release_state"]["elevation_angle_deg"], 51.2)
        self.assertEqual(
            measurement["release_state"]["release_epoch"]["representative_time_s"],
            1.4165,
        )
        self.assertEqual(
            measurement["release_state"]["uncertainty"]["speed_interval_mps"],
            [7.6, 8.2],
        )
        self.assertIn("release_fusion", report)


if __name__ == "__main__":
    unittest.main()
