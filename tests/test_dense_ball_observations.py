import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from backend import main
from backend.measurement import (
    BallObservationCandidate,
    DenseBallFrameObservation,
    DenseBallObservationEvidence,
)


class FakeCapture:
    def __init__(self, _path):
        self.index = 0
        self.current = -1

    def isOpened(self):
        return True

    def set(self, _property, value):
        self.index = int(value)
        return True

    def read(self):
        self.current = self.index
        self.index += 1
        return True, self.current

    def get(self, _property):
        return self.current * 100

    def release(self):
        pass


class DenseBallObservationTest(unittest.TestCase):
    def test_reuses_dense_observations_without_sharing_mutable_result(self):
        evidence = DenseBallObservationEvidence(
            "ok", 1, 1, fps=30,
            frames=[DenseBallFrameObservation(0, 0, "pts", "image", pose={"marker": 1})],
        )
        main.dense_observation_cache.clear()
        with (
            patch.object(main, "build_dense_ball_observations", return_value=evidence) as build,
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main, "encode_jpeg", return_value="image"),
        ):
            first = main.cached_dense_ball_observations(
                Path("shot.mp4"), {"frame_count": 1}, [], "a" * 64
            )
            self.assertIsNone(next(iter(main.dense_observation_cache.values())).frames[0].image_data_url)
            first.frames[0].pose["marker"] = 2
            second = main.cached_dense_ball_observations(
                Path("another-temp-name.mp4"), {"frame_count": 1}, [], "a" * 64
            )
        main.dense_observation_cache.clear()

        build.assert_called_once()
        self.assertEqual(first.status, second.status)
        self.assertIsNot(first, second)
        self.assertEqual(second.frames[0].pose["marker"], 1)

    def test_high_resolution_specialist_confirms_existing_general_track(self):
        class Model:
            def predict(self, images, **_kwargs):
                results = []
                for index in images:
                    x = 10 + 5 * index
                    box = SimpleNamespace(
                        cls=np.array([0]),
                        xyxy=np.array([[x, 10, x + 10, 20]], dtype=float),
                        conf=np.array([0.4]),
                    )
                    results.append(SimpleNamespace(boxes=[box]))
                return results

        frames = [
            DenseBallFrameObservation(
                index, index / 30, "pts", "image",
                general_ball_candidates=[BallObservationCandidate(
                    [10 + 5 * index, 10, 20 + 5 * index, 20],
                    15 + 5 * index, 15, 0.3, "coco",
                )],
            )
            for index in range(4)
        ]
        selected = main.select_dense_ball_track(frames, 1, 100, 100)
        with patch.object(main.cv2, "VideoCapture", FakeCapture):
            confirmed, count = main.confirm_general_track_at_high_resolution(
                "shot.mp4", selected, Model()
            )
        self.assertEqual(count, 4)
        self.assertEqual(sum(bool(frame.selected_ball_observation) for frame in confirmed), 4)
        self.assertTrue(all("release_ball_yolo_hi_res" in frame.selected_ball_observation.source for frame in confirmed))

    def test_short_missing_ball_gap_uses_confirmed_optical_flow(self):
        class MovingBallCapture:
            def __init__(self, _path):
                self.index = 0

            def set(self, _property, value):
                self.index = int(value)
                return True

            def read(self):
                image = np.zeros((80, 100, 3), dtype=np.uint8)
                cv2.circle(image, (20 + self.index * 3, 40), 5, (255, 255, 255), -1)
                self.index += 1
                return True, image

            def release(self):
                pass

        first = BallObservationCandidate([15, 35, 25, 45], 20, 40, 0.8, "coco")
        last = BallObservationCandidate([27, 35, 37, 45], 32, 40, 0.8, "coco")
        frames = [DenseBallFrameObservation(index, index / 30, "pts", "image") for index in range(5)]
        from dataclasses import replace
        frames[0] = replace(frames[0], selected_ball_observation=first)
        frames[4] = replace(frames[4], selected_ball_observation=last)
        evidence = DenseBallObservationEvidence("ok", 5, 5, fps=30, unique_selected_observation_count=2, frames=frames)
        with (
            patch.object(main, "_fill_confirmed_ball_gaps_csrt", side_effect=lambda _path, value: value),
            patch.object(main.cv2, "VideoCapture", MovingBallCapture),
        ):
            result = main.fill_confirmed_ball_gaps("shot.mp4", evidence)
        self.assertEqual(result.frames[2].display_ball_estimate["source"], "lk_endpoint_confirmed_bridge")
        self.assertAlmostEqual(result.frames[2].display_ball_estimate["center_x_px"], 26, delta=1)
        self.assertIsNone(result.frames[2].selected_ball_observation)
        self.assertEqual(main.dense_observations_to_ball_track(result, {}).detection_frame_count, 2)

    def test_general_ball_track_is_used_when_specialist_has_no_detections(self):
        frames = [
            DenseBallFrameObservation(
                index, index / 30, "pts", "image",
                general_ball_candidates=[BallObservationCandidate(
                    [10 + 5 * index, 10, 20 + 5 * index, 20],
                    15 + 5 * index, 15, 0.3, "coco",
                )],
            )
            for index in range(5)
        ]
        selected = main.select_dense_ball_track(frames, 2, 100, 100)
        self.assertEqual(sum(frame.selected_ball_observation is not None for frame in selected), 5)
        self.assertEqual(selected[2].selected_ball_observation.source, "coco")

    def test_single_specialist_outlier_does_not_hide_moving_general_track(self):
        frames = []
        for index in range(5):
            general = BallObservationCandidate(
                [10 + 6 * index, 10, 20 + 6 * index, 20],
                15 + 6 * index, 15, 0.5, "coco",
            )
            specialist = (
                [BallObservationCandidate([75, 75, 85, 85], 80, 80, 0.8, "release_ball_yolo")]
                if index == 2 else []
            )
            frames.append(DenseBallFrameObservation(
                index, index / 30, "pts", "image",
                general_ball_candidates=[general], release_ball_candidates=specialist,
            ))
        selected = main.select_dense_ball_track(frames, 2, 100, 100)
        self.assertEqual(sum(bool(frame.selected_ball_observation) for frame in selected), 5)
        self.assertTrue(all(frame.selected_ball_observation.source == "coco" for frame in selected))
        self.assertEqual(len(selected[2].release_ball_candidates), 1)

    def test_isolated_specialist_false_seed_yields_to_nearby_moving_specialist_track(self):
        positions = {4: (40, 80, 0.9), 6: (40, 30, 0.6), 8: (42, 20, 0.5), 9: (43, 15, 0.5)}
        frames = []
        for index in range(12):
            specialist = []
            if index in positions:
                x, y, confidence = positions[index]
                specialist = [BallObservationCandidate(
                    [x - 5, y - 5, x + 5, y + 5], x, y, confidence, "release_ball_yolo",
                )]
            frames.append(DenseBallFrameObservation(
                index, index / 30, "pts", "image", release_ball_candidates=specialist,
            ))
        selected = main.select_dense_ball_track(frames, 4, 100, 100)
        self.assertEqual(
            [frame.frame_index for frame in selected if frame.selected_ball_observation],
            [6, 8, 9],
        )

    def test_unverified_long_gap_drops_generic_prefix_before_confirmed_flight(self):
        general = BallObservationCandidate([10, 10, 20, 20], 15, 15, 0.5, "coco")
        confirmed = BallObservationCandidate([40, 10, 50, 20], 45, 15, 0.4, "release_ball_yolo_hi_res+coco")
        frames = [DenseBallFrameObservation(
            index, index / 30, "pts", "image",
            selected_ball_observation=general if index <= 2 else confirmed if index == 10 else None,
        ) for index in range(11)]
        evidence = DenseBallObservationEvidence(
            "ok", 11, 11, unique_selected_observation_count=4,
            missing_frame_count=7, frames=frames,
        )
        result = main.discard_disconnected_general_prefix(evidence)
        self.assertEqual(result.unique_selected_observation_count, 1)
        self.assertEqual(result.missing_frame_count, 10)
        self.assertTrue(all(frame.selected_ball_observation is None for frame in result.frames[:3]))
        self.assertIs(result.frames[10].selected_ball_observation, confirmed)

        connected = list(frames)
        connected[6] = DenseBallFrameObservation(
            6, 6 / 30, "pts", "image",
            display_ball_estimate={"source": "lk_endpoint_confirmed_bridge"},
        )
        verified = main.discard_disconnected_general_prefix(
            DenseBallObservationEvidence(
                "ok", 11, 11, unique_selected_observation_count=4,
                missing_frame_count=7, frames=connected,
            )
        )
        self.assertIs(verified.frames[0].selected_ball_observation, general)

    def test_stationary_general_boxes_do_not_create_fallback_track(self):
        ball = BallObservationCandidate([10, 10, 20, 20], 15, 15, 0.3, "coco")
        frames = [
            DenseBallFrameObservation(index, index / 30, "pts", "image", general_ball_candidates=[ball])
            for index in range(5)
        ]
        selected = main.select_dense_ball_track(frames, 2, 100, 100)
        self.assertTrue(all(frame.selected_ball_observation is None for frame in selected))

    def test_moving_general_track_can_start_after_isolated_release_box(self):
        frames = [DenseBallFrameObservation(
            index, index / 30, "pts", "image",
            general_ball_candidates=(
                [BallObservationCandidate([2, 70, 12, 80], 7, 75, 0.7, "coco")]
                if index == 2 else
                [BallObservationCandidate(
                    [20 + 6 * (index - 7), 10, 30 + 6 * (index - 7), 20],
                    25 + 6 * (index - 7), 15, 0.4, "coco",
                )] if index >= 7 else []
            ),
        ) for index in range(16)]
        selected = main.select_dense_ball_track(frames, 2, 120, 100)
        self.assertIsNone(selected[2].selected_ball_observation)
        self.assertEqual(sum(bool(frame.selected_ball_observation) for frame in selected), 9)

    def test_general_track_far_after_release_does_not_become_shot_ball(self):
        frames = [DenseBallFrameObservation(
            index, index / 30, "pts", "image",
            general_ball_candidates=(
                [BallObservationCandidate([10 + index, 60, 20 + index, 70], 15 + index, 65, 0.5, "coco")]
                if 35 <= index < 55 else []
            ),
        ) for index in range(60)]
        selected = main.select_dense_ball_track(frames, 2, 120, 100)
        self.assertTrue(all(frame.selected_ball_observation is None for frame in selected))

    def test_dense_scan_preserves_both_detectors_and_ambiguity(self):
        general = {
            0: [],
            1: [{"class_name": "ball", "xyxy": [1, 2, 5, 6], "confidence": 0.8, "source": "coco"}],
            2: [
                {"class_name": "ball", "xyxy": [1, 2, 5, 6], "confidence": 0.8, "source": "coco"},
                {"class_name": "ball", "xyxy": [7, 8, 11, 12], "confidence": 0.7, "source": "custom"},
            ],
            3: [],
        }
        release = {
            0: [],
            1: [{"bbox": [2, 3, 6, 7], "confidence": 0.9, "source": "release_ball_yolo"}],
            2: [
                {"bbox": [2, 3, 6, 7], "confidence": 0.9, "source": "release_ball_yolo"},
                {"bbox": [8, 9, 12, 13], "confidence": 0.6, "source": "release_ball_yolo"},
            ],
            3: [],
        }
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(main, "detect_frame", side_effect=lambda frame: general[frame]),
            patch.object(main, "release_ball_detections", side_effect=lambda frame, _model: release[frame]),
            patch.object(main, "encode_jpeg", return_value="data:image/jpeg;base64,test"),
        ):
            evidence = main.build_dense_ball_observations(
                "shot.mp4",
                {"frame_count": 4, "fps": 10, "width": 100, "height": 100},
            )

        self.assertEqual(evidence.scanned_frame_count, 4)
        self.assertEqual(evidence.general_ball_detected_frame_count, 2)
        self.assertEqual(evidence.general_multiple_frame_count, 1)
        self.assertEqual(evidence.release_ball_detected_frame_count, 2)
        self.assertEqual(evidence.release_multiple_frame_count, 1)
        self.assertEqual(evidence.unique_selected_observation_count, 2)
        self.assertEqual(evidence.missing_frame_count, 2)
        self.assertEqual(evidence.frames[0].release_ball_status, "MISSING")
        self.assertEqual(evidence.frames[1].release_ball_status, "DETECTED")
        self.assertIsNotNone(evidence.frames[1].selected_ball_observation)
        self.assertEqual(evidence.frames[2].release_ball_status, "MULTIPLE")
        self.assertIsNotNone(evidence.frames[2].selected_ball_observation)
        self.assertEqual(evidence.frames[1].timestamp, 0.1)

    def test_general_detector_bridges_release_detector_gaps(self):
        general = {
            0: [{"class_name": "ball", "xyxy": [10, 10, 20, 20], "confidence": 0.7, "source": "coco"}],
            1: [{"class_name": "ball", "xyxy": [16, 8, 26, 18], "confidence": 0.7, "source": "coco"}],
            2: [{"class_name": "ball", "xyxy": [22, 6, 32, 16], "confidence": 0.7, "source": "coco"}],
        }
        release = {
            0: [{"bbox": [10, 10, 20, 20], "confidence": 0.9, "source": "release_ball_yolo"}],
            1: [],
            2: [{"bbox": [22, 6, 32, 16], "confidence": 0.9, "source": "release_ball_yolo"}],
        }
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(main, "detect_frame", side_effect=lambda frame: general[frame]),
            patch.object(main, "release_ball_detections", side_effect=lambda frame, _model: release[frame]),
            patch.object(main, "encode_jpeg", return_value="data:image/jpeg;base64,test"),
        ):
            evidence = main.build_dense_ball_observations(
                "shot.mp4",
                {"frame_count": 3, "fps": 10, "width": 100, "height": 100},
                keyframes=[{"key": "release", "frame_index": 0}],
            )

        self.assertEqual(evidence.unique_selected_observation_count, 3)
        self.assertEqual(evidence.missing_frame_count, 0)
        self.assertEqual(evidence.frames[1].selected_ball_observation.source, "coco")

    def test_short_video_scans_every_frame(self):
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(main, "detect_frame", return_value=[]),
            patch.object(main, "release_ball_detections", return_value=[]),
            patch.object(main, "encode_jpeg", return_value="data:image/jpeg;base64,test"),
        ):
            evidence = main.build_dense_ball_observations(
                "shot.mp4",
                {"frame_count": 150, "fps": 30, "width": 852, "height": 480},
            )

        self.assertEqual(evidence.scan_stride, 1)
        self.assertEqual(evidence.scanned_frame_count, 150)

    def test_nine_second_clip_is_not_downsampled(self):
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(main, "detect_frame", return_value=[]),
            patch.object(main, "release_ball_detections", return_value=[]),
            patch.object(main, "encode_jpeg", return_value="image"),
        ):
            evidence = main.build_dense_ball_observations(
                "shot.mp4", {"frame_count": 270, "fps": 30, "width": 852, "height": 480}
            )
        self.assertEqual(evidence.scan_stride, 1)
        self.assertEqual(evidence.scanned_frame_count, 270)

    def test_long_upload_scans_every_frame_around_selected_shot(self):
        with (patch.object(main.cv2, "VideoCapture", FakeCapture),
              patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
              patch.object(main, "detect_frame", return_value=[]),
              patch.object(main, "release_ball_detections", return_value=[]),
              patch.object(main, "encode_jpeg", return_value="image")):
            evidence = main.build_dense_ball_observations(
                "shot.mp4", {"frame_count": 900, "fps": 30, "width": 852, "height": 480},
                keyframes=[{"key": "release", "frame_index": 450}],
            )
        self.assertEqual(evidence.scan_stride, 1)
        self.assertEqual(evidence.frames[0].frame_index, 360)
        self.assertEqual(evidence.frames[-1].frame_index, 510)
        self.assertEqual(evidence.scanned_frame_count, 151)

    def test_long_gap_cannot_jump_to_unrelated_high_confidence_ball(self):
        def candidate(x, confidence=0.9):
            return BallObservationCandidate([x - 5, 45, x + 5, 55], x, 50, confidence, "release_ball_yolo")

        frames = [
            DenseBallFrameObservation(index, index / 30, "pts", "image", release_ball_candidates=items)
            for index, items in enumerate(
                [[candidate(50)], [candidate(55)]] + [[] for _ in range(9)] + [[candidate(180, 0.99)]]
            )
        ]
        selected = main.select_dense_ball_track(frames, 0, 200, 100)
        self.assertIsNotNone(selected[1].selected_ball_observation)
        self.assertIsNone(selected[-1].selected_ball_observation)

    def test_three_held_ball_frames_do_not_hide_longer_flight(self):
        # Candidate centers from the original 120-frame 007_BV1oh4y1Q7RT_P02_C006 clip.
        centers = {
            39: (692, 242), 40: (689, 238), 41: (681, 231),
            50: (577, 119), 51: (565, 109), 53: (541, 95),
            55: (518, 84), 56: (506, 80), 61: (449, 72),
            62: (438, 73), 63: (427, 74), 65: (404, 82),
        }
        frames = []
        for index in range(70):
            candidates = []
            if index in centers:
                x, y = centers[index]
                candidates = [BallObservationCandidate(
                    [x - 12, y - 12, x + 12, y + 12], x, y, 0.7, "release_ball_yolo",
                )]
            frames.append(DenseBallFrameObservation(
                index, index / 30, "pts", "image", release_ball_candidates=candidates,
            ))
        selected = main.select_dense_ball_track(frames, 45, 852, 480)
        self.assertEqual(
            [frame.frame_index for frame in selected if frame.selected_ball_observation],
            [50, 51, 53, 55, 56, 61, 62, 63, 65],
        )

    def test_selected_count_and_frame_status_match_track(self):
        selected = BallObservationCandidate([5, 5, 15, 15], 10, 10, 0.8, "coco")
        evidence = DenseBallObservationEvidence(
            status="ok", total_frame_count=2, scanned_frame_count=2,
            release_ball_detected_frame_count=0, unique_selected_observation_count=1,
            missing_frame_count=1,
            frames=[
                DenseBallFrameObservation(0, 0, "pts", "image", selected_ball_observation=selected),
                DenseBallFrameObservation(1, 0.1, "pts", "image"),
            ],
        )
        track = main.dense_observations_to_ball_track(evidence, {"width": 200, "height": 100})
        self.assertEqual(track.detection_frame_count, 1)
        self.assertEqual([frame.status for frame in track.frames], ["ok", "no_detection"])

    def test_trajectory_quality_requires_80_percent_real_flight_frames(self):
        candidate = BallObservationCandidate([5, 5, 15, 15], 10, 10, 0.8, "release_ball_yolo")
        frames = [DenseBallFrameObservation(i, i / 30, "pts", "image",
                  selected_ball_observation=candidate if i < 7 else None,
                  display_ball_estimate={"source": "csrt_confirmed_bridge"} if i >= 7 else None)
                  for i in range(10)]
        evidence = DenseBallObservationEvidence("ok", 10, 10, fps=30, frames=frames)
        flight = SimpleNamespace(start_frame=0, end_frame=9, temporal_span_ms=300)
        quality = main.assess_ball_trajectory_quality(
            evidence, {"release_frame": 9}, SimpleNamespace(trusted_flight=flight)
        )
        self.assertTrue(quality["shot_motion"]["passes_80_percent"])
        self.assertFalse(quality["free_flight"]["passes_80_percent"])
        self.assertFalse(quality["flight_trajectory_ready"])
        frames[7] = DenseBallFrameObservation(7, 7 / 30, "pts", "image", selected_ball_observation=candidate)
        quality = main.assess_ball_trajectory_quality(
            evidence, {"release_frame": 9}, SimpleNamespace(trusted_flight=flight)
        )
        self.assertTrue(quality["flight_trajectory_ready"])

    def test_early_held_ball_does_not_count_as_shot_trajectory(self):
        ball = BallObservationCandidate([5, 5, 15, 15], 10, 10, 0.8, "release_ball_yolo")
        frames = [DenseBallFrameObservation(
            index, index / 30, "pts", "image",
            selected_ball_observation=ball if 1 <= index <= 3 else None,
        ) for index in range(24)]
        evidence = DenseBallObservationEvidence("ok", 24, 24, fps=30, frames=frames)
        quality = main.assess_ball_trajectory_quality(
            evidence, {"release_frame": 20, "deepest_knee_bend": {"frame_index": 17}},
            SimpleNamespace(trusted_flight=None),
        )
        self.assertEqual(quality["shot_motion"]["direct_frame_count"], 0)
        self.assertIn("不显示球路", quality["reason"])

    def test_observed_ball_after_release_can_be_reviewed_without_physical_flight(self):
        indices = [50, 51, 53, 55, 56, 61, 62, 63, 65]
        frames = []
        for index in range(70):
            ball = None
            if index in indices:
                x = 577 - (index - 50) * 11
                ball = BallObservationCandidate([x - 12, 60, x + 12, 84], x, 72, 0.7, "release_ball_yolo")
            frames.append(DenseBallFrameObservation(
                index, index / 30, "pts", "image", selected_ball_observation=ball,
            ))
        evidence = DenseBallObservationEvidence("ok", 70, 70, fps=30, frames=frames)
        measurement = SimpleNamespace(trusted_flight=None)
        quality = main.assess_ball_trajectory_quality(evidence, {"release_frame": 45}, measurement)
        self.assertEqual(quality["post_release_observed"]["direct_frame_count"], 9)
        self.assertTrue(quality["post_release_observed"]["displayable"])
        self.assertFalse(quality["flight_trajectory_ready"])
        fallback = main.assess_ball_trajectory_quality(
            evidence, {"release_frame": 45, "release_event_status": "UNVERIFIED_FALLBACK"}, measurement,
        )
        self.assertFalse(fallback["post_release_observed"]["displayable"])

    def test_internal_gap_tracking_needs_detector_endpoint(self):
        import numpy as np

        class ImageCapture(FakeCapture):
            def read(self):
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

        class FakeTracker:
            def __init__(self):
                self.step = 0

            def init(self, _image, _box):
                pass

            def update(self, _image):
                self.step += 1
                return True, (10 + 2 * self.step, 10, 10, 10)

        first = BallObservationCandidate([10, 10, 20, 20], 15, 15, 0.8, "release_ball_yolo")
        last = BallObservationCandidate([16, 10, 26, 20], 21, 15, 0.8, "release_ball_yolo")
        frames = [DenseBallFrameObservation(i, i / 30, "pts", "image") for i in range(4)]
        from dataclasses import replace
        frames[0] = replace(frames[0], selected_ball_observation=first)
        frames[3] = replace(frames[3], selected_ball_observation=last)
        evidence = DenseBallObservationEvidence("ok", 4, 4, fps=30, frames=frames)
        with (patch.object(main.cv2, "VideoCapture", ImageCapture),
              patch.object(main.cv2, "TrackerCSRT_create", side_effect=FakeTracker, create=True)):
            filled = main.fill_confirmed_ball_gaps("shot.mp4", evidence)
        self.assertEqual(filled.frames[1].display_ball_estimate["source"], "csrt_confirmed_bridge")
        self.assertIsNone(filled.frames[1].selected_ball_observation)

    def test_visible_motion_window_stops_only_at_confirmed_top_exit(self):
        ball = BallObservationCandidate([10, 1, 30, 21], 20, 11, 0.8, "release_ball_yolo")
        frames = [DenseBallFrameObservation(i, i / 30, "pts", "image",
                  selected_ball_observation=ball if i <= 4 else None) for i in range(8)]
        evidence = DenseBallObservationEvidence("ok", 8, 8, fps=30, frames=frames)
        quality = main.assess_ball_trajectory_quality(
            evidence, {"release_frame": 7, "deepest_knee_bend": {"frame_index": 0}},
            SimpleNamespace(trusted_flight=None),
        )
        self.assertEqual(quality["shot_motion"]["end_frame"], 4)
        self.assertTrue(quality["shot_motion"]["passes_80_percent"])
        self.assertIn("出画", quality["shot_motion_visibility_end_reason"])

    def test_confirmed_tracker_bridge_is_display_only(self):
        class FakeTracker:
            def __init__(self):
                self.step = 0

            def init(self, _image, _box):
                pass

            def update(self, _image):
                self.step += 1
                return True, (10 + 2 * self.step, 10, 10, 10)

        first = BallObservationCandidate([10, 10, 20, 20], 15, 15, 0.8, "release_ball_yolo")
        last = BallObservationCandidate([16, 10, 26, 20], 21, 15, 0.8, "release_ball_yolo")
        frames = [
            DenseBallFrameObservation(index, index / 30, "pts", "image")
            for index in range(4)
        ]
        frames[0].release_ball_candidates.append(first)
        frames[3].release_ball_candidates.append(last)
        from dataclasses import replace
        frames[3] = replace(frames[3], selected_ball_observation=last)
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main.cv2, "TrackerCSRT_create", side_effect=FakeTracker, create=True),
        ):
            bridged = main.bridge_ball_display_track("shot.mp4", frames, 30)

        self.assertIs(bridged[0].selected_ball_observation, first)
        self.assertIsNone(bridged[1].selected_ball_observation)
        self.assertEqual(bridged[1].display_ball_estimate["center_x_px"], 17)
        self.assertEqual(bridged[2].display_ball_estimate["source"], "csrt_confirmed_bridge")
        evidence = DenseBallObservationEvidence(
            status="ok", total_frame_count=4, scanned_frame_count=4,
            unique_selected_observation_count=2, missing_frame_count=2, frames=bridged,
        )
        self.assertEqual(main.dense_observations_to_ball_track(evidence, {}).detection_frame_count, 2)

    def test_tracker_bridge_rejects_endpoint_disagreement(self):
        class DriftingTracker:
            def init(self, _image, _box):
                pass

            def update(self, _image):
                return True, (80, 80, 10, 10)

        first = BallObservationCandidate([10, 10, 20, 20], 15, 15, 0.8, "release_ball_yolo")
        last = BallObservationCandidate([16, 10, 26, 20], 21, 15, 0.8, "release_ball_yolo")
        frames = [DenseBallFrameObservation(i, i / 30, "pts", "image") for i in range(4)]
        frames[0].release_ball_candidates.append(first)
        from dataclasses import replace
        frames[3] = replace(frames[3], selected_ball_observation=last)
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main.cv2, "TrackerCSRT_create", side_effect=DriftingTracker, create=True),
        ):
            result = main.bridge_ball_display_track("shot.mp4", frames, 30)
        self.assertIs(result, frames)
        self.assertTrue(all(frame.display_ball_estimate is None for frame in result))

    def test_pre_release_estimates_require_hand_proximity(self):
        from dataclasses import replace

        class PoseCapture(FakeCapture):
            def read(self):
                return True, SimpleNamespace(shape=(100, 100, 3))

        class BackwardTracker:
            def __init__(self):
                self.step = 0

            def init(self, _image, _box):
                pass

            def update(self, _image):
                self.step += 1
                return True, (16 - 2 * self.step, 10, 10, 10)

        selected = BallObservationCandidate([16, 10, 26, 20], 21, 15, 0.8, "release_ball_yolo")
        frames = [
            DenseBallFrameObservation(
                i, i / 30, "pts", "image",
                pose={"keypoints": [{"name": "left_wrist", "x": 15 + 2 * i, "y": 15, "confidence": 0.9}]},
            )
            for i in range(4)
        ]
        frames[3] = replace(frames[3], selected_ball_observation=selected)
        evidence = DenseBallObservationEvidence(status="ok", total_frame_count=4, scanned_frame_count=4, frames=frames)
        with (
            patch.object(main.cv2, "VideoCapture", PoseCapture),
            patch.object(main.cv2, "TrackerCSRT_create", side_effect=BackwardTracker, create=True),
        ):
            result = main.estimate_handheld_ball_prefix("shot.mp4", evidence, 3)
        self.assertEqual([item.display_ball_estimate["source"] for item in result.frames[:3]], ["csrt_hand_constrained"] * 3)
        self.assertIsNone(result.frames[0].selected_ball_observation)

        distant = replace(frames[2], pose={"keypoints": [{"name": "left_wrist", "x": 95, "y": 95, "confidence": 0.9}]})
        with (
            patch.object(main.cv2, "VideoCapture", PoseCapture),
            patch.object(main.cv2, "TrackerCSRT_create", side_effect=BackwardTracker, create=True),
        ):
            rejected = main.estimate_handheld_ball_prefix("shot.mp4", replace(evidence, frames=[*frames[:2], distant, frames[3]]), 3)
        self.assertTrue(all(item.display_ball_estimate is None for item in rejected.frames[:3]))

    def test_interactive_scan_skips_redundant_general_detector(self):
        with (
            patch.object(main.cv2, "VideoCapture", FakeCapture),
            patch.object(main, "get_release_ball_model", return_value=(object(), None, None)),
            patch.object(main, "detect_frame") as general_detector,
            patch.object(
                main,
                "release_ball_detections",
                return_value=[{
                    "bbox": [2, 3, 6, 7],
                    "confidence": 0.9,
                    "source": "release_ball_yolo",
                }],
            ),
            patch.object(main, "encode_jpeg", return_value="data:image/jpeg;base64,test"),
        ):
            evidence = main.build_dense_ball_observations(
                "shot.mp4",
                {"frame_count": 2, "fps": 10, "width": 100, "height": 100},
                include_general_detector=False,
            )

        general_detector.assert_not_called()
        self.assertEqual(evidence.release_ball_detected_frame_count, 2)
        self.assertEqual(evidence.unique_selected_observation_count, 2)

    def test_measurement_membership_is_added_without_changing_observations(self):
        evidence = DenseBallObservationEvidence(
            status="ok",
            total_frame_count=3,
            scanned_frame_count=3,
            frames=[
                DenseBallFrameObservation(index, index / 10, "pts", "image")
                for index in range(3)
            ],
        )
        measurement = SimpleNamespace(
            trusted_flight=SimpleNamespace(start_frame=1, end_frame=2),
            release_state=SimpleNamespace(
                release_epoch=SimpleNamespace(lower_time_s=0.0, upper_time_s=0.1)
            ),
        )

        result = main.add_measurement_membership(evidence, measurement)

        self.assertEqual(
            [item.trusted_flight_membership for item in result.frames],
            [False, True, True],
        )
        self.assertEqual(
            [item.release_epoch_membership for item in result.frames],
            [True, True, False],
        )
        self.assertEqual(result.frames[1].image_data_url, "image")


if __name__ == "__main__":
    unittest.main()
