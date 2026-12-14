import contextlib
from dataclasses import replace
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from backend.p_eye_state_aware_fusion import Candidate
from scripts.run_p_eye_product_v3 import (
    dual_wrist_release_fallback,
    extend_direct_hand_prefix,
    extend_motion_consistent_x1_suffix,
    first_hard_scene_cut,
    inference_devices,
    late_strong_flight_anchor,
    pose_pool_launch_anchor,
    pose_pool_release_epoch,
    pose_sidecar_anchor,
    pose_gap_launch_anchor,
    preserve_available_identity_baseline,
    reconcile_release_pose_interval,
    product_release_pose_anchor,
    product_release_pose_epoch_bridge,
    recover_supported_display_track,
    reverse_correspondence_bridge,
    retry_opposite_arm_after_action_withhold,
    retry_pose_release_candidates_after_action_withhold,
    shot_action_gate,
    withhold_identity_dependent_release,
)
from scripts.run_p_eye_frozen_first_pass import main as frozen_first_pass_main
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v2_tapnext_ablation import automatic_anchor
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import build_identity
from scripts.run_p_eye_x2_release_bridge import withheld_human_ball_release


def observed(frame: int, x: float, sources=("rf_detr_medium", "rf_detr_large")) -> dict:
    return {
        "frame_index": frame,
        "center_x_px": x,
        "center_y_px": 20.0,
        "apparent_short_side_px": 10.0,
        "observation_type": "OBSERVED_MULTI_EYE",
        "sources": list(sources),
        "evidence": [{"source": source} for source in sources],
    }


def pose_frame(frame: int, left_wrist_x: float = 0.0, confidence: float = 0.9) -> dict:
    keypoints = [[0.0, 0.0] for _ in range(17)]
    keypoints[9] = [left_wrist_x, 20.0]
    keypoints[10] = [100.0, 20.0]
    scores = [0.0 for _ in range(17)]
    scores[9] = confidence
    scores[10] = confidence
    return {
        "frame_index": frame,
        "pose": {"keypoints": keypoints, "confidence": scores},
    }


def candidate(
    frame: int,
    x: float,
    score: float = 0.2,
    sources=("release_ball_v2", "rf_detr_medium"),
    detector_score: float | None = None,
    size: float = 10.0,
) -> Candidate:
    return Candidate(
        frame_index=frame,
        timestamp=frame / 30,
        observation_id=f"candidate-{frame}-{x}",
        center_x=x,
        center_y=20.0,
        short_side=size,
        raw_confidence=score,
        detector_score=score if detector_score is None else detector_score,
        sources=sources,
        forward_support=0.0,
        backward_support=0.0,
    )


def shot_pose(frame: int, angle_degrees: float = 0.0, knees_visible: bool = True) -> dict:
    angle = math.radians(angle_degrees)
    down = (math.sin(angle), math.cos(angle))
    across = (-down[1], down[0])
    shoulder = (200.0, 200.0)
    knee = (shoulder[0] + 100.0 * down[0], shoulder[1] + 100.0 * down[1])
    keypoints = [[0.0, 0.0] for _ in range(17)]
    scores = [0.0 for _ in range(17)]
    for index, center, offset in ((5, shoulder, -15.0), (6, shoulder, 15.0),
                                  (13, knee, -12.0), (14, knee, 12.0)):
        keypoints[index] = [center[0] + offset * across[0], center[1] + offset * across[1]]
        scores[index] = 0.9 if knees_visible or index < 13 else 0.0
    return {"frame_index": frame, "pose": {"keypoints": keypoints, "confidence": scores}}


def shot_track(angle_degrees: float, body_positions: list[float]) -> dict:
    angle = math.radians(angle_degrees)
    down = (math.sin(angle), math.cos(angle))
    track = []
    for frame, position in enumerate(body_positions, 10):
        item = observed(frame, 200.0 + position * down[0])
        item["center_y_px"] = 200.0 + position * down[1]
        track.append(item)
    return {"track": track}


class PoseReleaseIntervalUnionTests(unittest.TestCase):
    def setUp(self):
        self.release = {"summary": {"strict_release_frame": 38, "release_epoch_frames": [37, 38], "trusted_flight_frames": [39, 54]}}

    def test_overlapping_later_confirmation_preserves_uncertainty(self):
        with patch("scripts.run_p_eye_product_v3.pose_pool_release_epoch", return_value={"last_contact": 37, "strict_frame": 39}), patch("scripts.run_p_eye_product_v3.tf_gate", return_value={"status": "AVAILABLE"}):
            result, detail = reconcile_release_pose_interval({}, self.release, [], {"status": "AVAILABLE"})
        self.assertEqual(result["summary"]["release_epoch_frames"], [37, 39])
        self.assertEqual(result["summary"]["trusted_flight_frames"], [40, 54])
        self.assertEqual(self.release["summary"]["strict_release_frame"], 38)
        self.assertIsNotNone(detail)

    def test_disjoint_event_does_not_change_release(self):
        with patch("scripts.run_p_eye_product_v3.pose_pool_release_epoch", return_value={"last_contact": 45, "strict_frame": 47}):
            result, detail = reconcile_release_pose_interval({}, self.release, [], {"status": "AVAILABLE"})
        self.assertIs(result, self.release)
        self.assertIsNone(detail)

    def test_later_interval_without_qualified_flight_is_not_admitted(self):
        with patch("scripts.run_p_eye_product_v3.pose_pool_release_epoch", return_value={"last_contact": 37, "strict_frame": 39}), patch("scripts.run_p_eye_product_v3.tf_gate", return_value={"status": "WITHHELD"}):
            result, detail = reconcile_release_pose_interval({}, self.release, [], {"status": "AVAILABLE"})
        self.assertIs(result, self.release)
        self.assertIsNone(detail)


class DirectLaunchPrefixTests(unittest.TestCase):
    def test_actual_launch_not_earliest_held_ball_seeds_backward_motion(self):
        identity = {
            "track": [observed(0, 0), observed(1, 0), observed(9, 0), observed(10, 100), observed(11, 110)],
            "recovery_v3_gap_aware": {"detail": [{"frame": 10, "status": "STRONG_MULTI_EYE_HAND_ANCHOR"}]},
        }
        pools = {9: [candidate(9, 90, 0.7), candidate(9, 0, 0.9)]}
        result, detail = extend_direct_hand_prefix(identity, {}, pools, [pose_frame(9)])
        self.assertEqual(next(item for item in result["track"] if item["frame_index"] == 9)["center_x_px"], 90)
        self.assertEqual(identity["track"][2]["center_x_px"], 0)
        self.assertTrue(any(item["status"] == "DIRECT_LAUNCH_PREFIX" for item in detail))

    def test_motion_linked_ball_beats_weak_wrist_box(self):
        identity = {"track": [observed(10, 100), observed(11, 110)]}
        pools = {8: [candidate(8, 80, 0.7)], 9: [candidate(9, 90, 0.7), candidate(9, 0, 0.08)]}
        result, detail = extend_direct_hand_prefix(identity, {}, pools, [pose_frame(8), pose_frame(9)])
        track = {item["frame_index"]: item for item in result["track"]}
        self.assertEqual(track[9]["center_x_px"], 90)
        self.assertEqual(track[8]["center_x_px"], 80)
        self.assertTrue(any(item["status"] == "DIRECT_LAUNCH_PREFIX" for item in detail))
        self.assertEqual(len(identity["track"]), 2)

    def test_ambiguous_launch_does_not_override_hand_prefix(self):
        identity = {"track": [observed(10, 100), observed(11, 110)]}
        pools = {9: [candidate(9, 89.8, 0.7), candidate(9, 90.2, 0.7), candidate(9, 0, 0.08)]}
        result, detail = extend_direct_hand_prefix(identity, {}, pools, [pose_frame(9)])
        self.assertNotIn(9, [item["frame_index"] for item in result["track"]])
        self.assertFalse(any(item["status"] == "DIRECT_LAUNCH_PREFIX" for item in detail))

    def test_launch_gap_does_not_bridge_to_unrelated_earlier_ball(self):
        identity = {"track": [observed(10, 100), observed(11, 110)]}
        pools = {8: [candidate(8, 80, 0.7)], 9: []}
        result, detail = extend_direct_hand_prefix(identity, {}, pools)
        self.assertEqual(result, identity)
        self.assertEqual(detail, [])


class ProductEyeSuffixTests(unittest.TestCase):
    def test_pool_launch_allows_only_qualified_known_shooter_in_multi_person_frames(self):
        poses = [pose_frame(frame) for frame in range(5)]
        for row in poses:
            row["pose"].update({"person_count": 2, "selection": "qualified_product_pose_context",
                                "shooter_track_id": 7, "shooter_selection_confidence": 0.95})
        launch = (2, candidate(2, 0), 2, 30.0, "pose_gap")
        with patch("scripts.run_p_eye_product_v3.pose_gap_launch_anchor", return_value=launch):
            self.assertIsNotNone(pose_pool_launch_anchor({}, poses, 30))
            poses[2]["pose"].pop("selection")
            self.assertIsNone(pose_pool_launch_anchor({}, poses, 30))
            poses[2]["pose"]["selection"] = "qualified_product_pose_context"
            poses[2]["pose"]["identity_break"] = True
            self.assertIsNone(pose_pool_launch_anchor({}, poses, 30))

    release = {
        "summary": {
            "strict_release_frame": 10,
            "release_epoch_frames": [9, 10],
            "trusted_flight_frames": [11, 13],
        },
        "human_ball_release": {"fps": 30.0},
    }
    available = {"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient"}

    def test_missing_x2_event_bootstraps_only_from_wrist_linked_upward_path(self):
        poses = [pose_frame(frame) for frame in range(11)]
        for row in poses:
            row["pose"].update({
                "shooter_track_id": 1,
                "person_count": 1,
                "identity_break": False,
                "shooter_selection_confidence": 0.95,
            })
            confidence = row["pose"]["confidence"]
            for index in (0, 5, 6):
                confidence[index] = 0.9
        pools = {}
        for frame in range(5, 11):
            item = candidate(frame, 0.0, score=0.9, detector_score=0.9)
            item = replace(item, center_y=20.0 - 15.0 * (frame - 5))
            pools[frame] = [item]

        anchor = pose_pool_launch_anchor(pools, poses, 30.0)

        self.assertIsNotNone(anchor)
        self.assertEqual(anchor[2], 6)
        self.assertEqual(anchor[4], "pose_pool_launch")
        self.assertIsNone(pose_pool_launch_anchor(pools, [], 30.0))

    def test_pose_pool_launch_uses_nearest_valid_hand_ball_epoch(self):
        left = {
            "valid_epoch": True, "shooting_side": "left",
            "last_contact": 38, "strict_frame": 58,
            "minimum_wrist_ball_distance_diameters": 0.4,
        }
        right = {
            "valid_epoch": True, "shooting_side": "right",
            "last_contact": 56, "strict_frame": 58,
            "minimum_wrist_ball_distance_diameters": 0.7,
        }
        with patch(
            "scripts.run_p_eye_product_v3._decode_release_attempt",
            side_effect=[left, right],
        ):
            attempt = pose_pool_release_epoch([], {}, 56)

        self.assertIs(attempt, right)

    def test_pool_release_search_keeps_launch_contact_before_late_strong_anchor(self):
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={"valid_epoch": False}) as decode:
            self.assertIsNone(pose_pool_release_epoch([], {}, 118, release_hint=108))
        self.assertEqual(len(decode.call_args_list), 2)
        for call in decode.call_args_list:
            self.assertEqual(call.args[-2:], (100, 138))

    def test_pool_release_search_without_hint_keeps_existing_window(self):
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={"valid_epoch": False}) as decode:
            self.assertIsNone(pose_pool_release_epoch([], {}, 118))
        self.assertEqual(decode.call_args_list[0].args[-2:], (110, 138))

    def test_failed_early_action_retries_supported_opposite_arm(self):
        release = {
            "pose": {
                "pose_preferred_shooting_side": "left",
                "pose_preferred_release_frame": 20,
            },
            "human_ball_release": {"release_search": {"selected_side": "left"}},
            "summary": {"strict_release_frame": 10},
        }
        proposed = {
            "pose": release["pose"],
            "human_ball_release": release["human_ball_release"],
            "summary": {"strict_release_frame": 22},
        }
        identity = {"track": []}
        for frame, y in ((22, 25.0), (23, 15.0), (24, 5.0)):
            item = observed(frame, 20.0)
            item.update({
                "center_y_px": y,
                "raw_confidence": 0.9,
                "detector_score": 0.9,
            })
            identity["track"].append(item)
        poses = [
            {
                "frame_index": frame,
                "pose": {
                    "shooter_track_id": 7,
                    "person_count": 1,
                    "identity_break": False,
                    "shooter_selection_confidence": 0.95,
                },
            }
            for frame in range(18, 23)
        ]
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={
            "valid_epoch": True,
            "states": [{
                "frame": 19, "contact_state": "LIKELY_CONTACT",
                "wrist_ball_distance_diameters": 1.1,
            }],
            "last_contact": 19,
        }) as decode, patch(
            "scripts.run_p_eye_product_v3.frozen_release_for_identity",
            return_value=(proposed, None),
        ), patch(
            "scripts.run_p_eye_product_v3.tf_gate",
            return_value={
                "status": "WITHHELD",
                "reason": "insufficient_direct_early_flight_observations",
            },
        ), patch("scripts.run_p_eye_product_v3.shot_action_gate", return_value={
            "status": "WITHHELD", "reason": "release_candidate_has_no_upward_shot_flight",
            "upward_flight_diameters": 0.45,
        }):
            retried, qualification, detail = retry_opposite_arm_after_action_withhold(
                identity, release, poses, {
                    "status": "WITHHELD",
                    "reason": "release_candidate_has_no_upward_shot_flight",
                },
            )

        self.assertIs(retried, proposed)
        self.assertEqual(qualification["status"], "AVAILABLE")
        self.assertEqual(qualification["reason"], "opposite_arm_direct_top_exit_candidate")
        self.assertEqual(detail["selected_side"], "right")
        self.assertEqual(detail["release_frame"], 22)
        self.assertEqual(decode.call_args.args[2], "right")
        self.assertEqual(retried["summary"]["trusted_flight_status"], "AVAILABLE_SHORT_TOP_EXIT")
        self.assertEqual(qualification["release_epoch_frames"], [19, 22])

    def test_top_exit_retry_rejects_static_top_candidate(self):
        release = {
            "pose": {"pose_preferred_shooting_side": "left", "pose_preferred_release_frame": 20},
            "human_ball_release": {"release_search": {"selected_side": "left"}},
            "summary": {"strict_release_frame": 10},
        }
        proposed = {**release, "summary": {"strict_release_frame": 22}}
        identity = {"track": []}
        for frame, y in ((22, 5.0), (23, 5.0), (24, 5.0)):
            item = observed(frame, 20.0)
            item.update(center_y_px=y, raw_confidence=0.9, detector_score=0.9)
            identity["track"].append(item)
        poses = [{
            "frame_index": frame,
            "pose": {
                "shooter_track_id": 7, "person_count": 1, "identity_break": False,
                "shooter_selection_confidence": 0.95,
            },
        } for frame in range(18, 23)]
        original = {"status": "WITHHELD", "reason": "release_candidate_has_no_upward_shot_flight"}
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={
            "valid_epoch": True,
            "states": [{
                "frame": 19, "contact_state": "LIKELY_CONTACT",
                "wrist_ball_distance_diameters": 1.1,
            }],
            "last_contact": 19,
        }), patch(
            "scripts.run_p_eye_product_v3.frozen_release_for_identity", return_value=(proposed, None),
        ), patch(
            "scripts.run_p_eye_product_v3.tf_gate",
            return_value={"status": "AVAILABLE", "reason": "direct_observation_only"},
        ), patch(
            "scripts.run_p_eye_product_v3.shot_action_gate",
            return_value={
                "status": "WITHHELD", "reason": "release_candidate_has_no_upward_shot_flight",
                "upward_flight_diameters": 0.45,
            },
        ):
            retried, qualification, detail = retry_opposite_arm_after_action_withhold(
                identity, release, poses, original,
            )

        self.assertIs(retried, release)
        self.assertIs(qualification, original)
        self.assertIsNone(detail)

    def test_top_exit_retry_ignores_weak_reappearance_after_exit(self):
        release = {
            "pose": {"pose_preferred_shooting_side": "left", "pose_preferred_release_frame": 22},
            "human_ball_release": {"release_search": {"selected_side": "left"}},
            "summary": {"strict_release_frame": 10},
        }
        proposed = {**release, "summary": {"strict_release_frame": 22}}
        identity = {"track": []}
        for frame, y in ((22, 25.0), (23, 15.0), (24, 5.0)):
            item = observed(frame, 20.0)
            item.update(center_y_px=y, raw_confidence=0.9, detector_score=0.9)
            identity["track"].append(item)
        weak = observed(25, 20.0)
        weak.update(
            center_y_px=30.0,
            observation_type="OBSERVED_LOW_CONF_RESCUED",
            raw_confidence=0.1,
            detector_score=0.1,
        )
        identity["track"].append(weak)
        poses = [{
            "frame_index": frame,
            "pose": {
                "shooter_track_id": 7, "person_count": 1, "identity_break": False,
                "shooter_selection_confidence": 0.95,
            },
        } for frame in range(18, 23)]
        original = {"status": "WITHHELD", "reason": "release_candidate_has_no_upward_shot_flight"}
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={
            "valid_epoch": True,
            "states": [{
                "frame": 19, "contact_state": "LIKELY_CONTACT",
                "wrist_ball_distance_diameters": 1.1,
            }],
            "last_contact": 19,
        }), patch(
            "scripts.run_p_eye_product_v3.frozen_release_for_identity", return_value=(proposed, None),
        ), patch(
            "scripts.run_p_eye_product_v3.tf_gate",
            return_value={"status": "WITHHELD", "reason": "insufficient_direct_early_flight_observations"},
        ), patch(
            "scripts.run_p_eye_product_v3.shot_action_gate",
            return_value={
                "status": "WITHHELD", "reason": "release_candidate_has_no_upward_shot_flight",
                "upward_flight_diameters": 0.45,
            },
        ):
            retried, qualification, detail = retry_opposite_arm_after_action_withhold(
                identity, release, poses, original,
            )

        self.assertIs(retried, proposed)
        self.assertEqual(qualification["status"], "AVAILABLE")
        self.assertEqual(retried["summary"]["trusted_flight_frames"], [23, 24])
        self.assertIsNotNone(detail)

    def test_missing_primary_release_continues_to_next_pose_event(self):
        release = {
            "pose": {"pose_preferred_release_frame": 20, "pose_preferred_shooting_side": "right"},
            "human_ball_release": {"release_search": {"selected_side": "right"}},
            "summary": {"strict_release_frame": 22},
        }
        proposed = {**release, "summary": {"strict_release_frame": 57}}
        candidates = [
            {"frame_index": 20, "shooting_side": "right"},
            {"frame_index": 55, "shooting_side": "right"},
        ]
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={
            "valid_epoch": True,
            "states": [{"frame": 55, "contact_state": "LIKELY_CONTACT"}],
            "last_contact": 55,
        }) as decode, patch(
            "scripts.run_p_eye_product_v3.frozen_release_for_identity",
            return_value=(proposed, None),
        ), patch(
            "scripts.run_p_eye_product_v3.tf_gate",
            return_value={"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient"},
        ), patch(
            "scripts.run_p_eye_product_v3.shot_action_gate",
            return_value={"status": "AVAILABLE", "reason": "direct_ball_and_shot_action_evidence_sufficient"},
        ):
            retried, qualification, detail = retry_pose_release_candidates_after_action_withhold(
                {}, release, [], {
                    "status": "WITHHELD", "reason": "missing_strict_release",
                }, candidates,
            )

        self.assertIs(retried, proposed)
        self.assertEqual(qualification["status"], "AVAILABLE")
        self.assertEqual(detail["selected_pose_frame"], 55)
        self.assertEqual(decode.call_args.args[4:6], (37, 75))

    def test_continuous_dribble_rejects_every_later_pose_event(self):
        release = {
            "pose": {"pose_preferred_release_frame": 20, "pose_preferred_shooting_side": "right"},
            "human_ball_release": {"release_search": {"selected_side": "right"}},
            "summary": {"strict_release_frame": 22},
        }
        original = {
            "status": "WITHHELD", "reason": "release_candidate_below_knees_consistent_with_dribble",
        }
        with patch("scripts.run_p_eye_product_v3._decode_release_attempt", return_value={
            "valid_epoch": True,
            "states": [{"frame": 55, "contact_state": "LIKELY_CONTACT"}],
            "last_contact": 55,
        }), patch(
            "scripts.run_p_eye_product_v3.frozen_release_for_identity",
            return_value=(release, None),
        ), patch(
            "scripts.run_p_eye_product_v3.tf_gate",
            return_value={"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient"},
        ), patch(
            "scripts.run_p_eye_product_v3.shot_action_gate",
            return_value=original,
        ):
            retried, qualification, detail = retry_pose_release_candidates_after_action_withhold(
                {}, release, [], original,
                [{"frame_index": 55, "shooting_side": "right"}],
            )

        self.assertIs(retried, release)
        self.assertIs(qualification, original)
        self.assertIsNone(detail)

    def test_pair_051_hard_cut_is_found_at_first_new_scene_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = Path(directory)
            for frame in range(5):
                value = 0 if frame < 3 else 255
                cv2.imwrite(
                    str(frames / f"frame_{frame:06d}.jpg"),
                    np.full((48, 64, 3), value, dtype=np.uint8),
                )

            cut = first_hard_scene_cut(frames, 0, 4)

        self.assertEqual(cut, 3)

    def test_pair_050_shaped_flight_is_not_product_qualified(self):
        centers = [
            (177.85, 157.81), (158.59, 167.69), (141.99, 168.66),
            (151.82, 157.67), (113.25, 181.06), (99.72, 173.71),
            (99.75, 163.73), (85.30, 158.55), (53.42, 155.72),
            (48.10, 155.58),
        ]
        track = []
        for frame, (x, y) in enumerate(centers, 75):
            item = observed(frame, x)
            item.update(center_y_px=y, raw_confidence=0.8)
            track.append(item)

        result = tf_gate({"track": track}, {"summary": {"strict_release_frame": 74}})

        self.assertEqual(result["status"], "WITHHELD")
        self.assertEqual(
            result["reason"],
            "direct_flight_has_repeated_abrupt_direction_reversals",
        )
        release = {"summary": {
            "strict_release_frame": 74,
            "release_epoch_frames": [73, 74],
            "trusted_flight_frames": [75, 84],
        }}

        withheld = withhold_identity_dependent_release(release, result)

        self.assertIsNone(withheld["summary"]["strict_release_frame"])
        self.assertEqual(withheld["summary"]["release_epoch_frames"], [None, None])
        self.assertEqual(result["reason"], "direct_flight_has_repeated_abrupt_direction_reversals")

    def test_scene_cut_does_not_erase_supported_release(self):
        release = {"summary": {
            "strict_release_frame": 40,
            "release_epoch_frames": [39, 40],
        }}

        kept = withhold_identity_dependent_release(release, {
            "status": "WITHHELD",
            "reason": "hard_scene_cut_intersects_trusted_flight",
        })

        self.assertIs(kept, release)

    def test_static_background_identity_withholds_release(self):
        release = {"summary": {
            "strict_release_frame": 19,
            "release_epoch_frames": [6, 19],
        }}

        withheld = withhold_identity_dependent_release(release, {
            "status": "WITHHELD",
            "reason": "static_or_background_track_has_no_sufficient_direct_ball_evidence",
        })

        self.assertIsNone(withheld["summary"]["strict_release_frame"])

    def test_downward_dribble_is_withheld_and_release_is_cleared(self):
        result = shot_action_gate(
            shot_track(0, [120.0, 130.0, 140.0, 150.0, 160.0, 170.0]), self.release,
            [shot_pose(frame) for frame in range(10, 16)], self.available,
        )

        self.assertEqual(result["reason"], "release_candidate_below_knees_consistent_with_dribble")
        withheld = withhold_identity_dependent_release(self.release, result)
        self.assertIsNone(withheld["summary"]["strict_release_frame"])
        self.assertEqual(withheld["summary"]["release_epoch_frames"], [None, None])
        self.assertEqual(withheld["summary"]["trusted_flight_frames"], [None, None])

    def test_low_rebound_rising_toward_hand_is_still_withheld(self):
        result = shot_action_gate(
            shot_track(0, [130.0, 125.0, 120.0, 115.0, 110.0, 105.0, 90.0]), self.release,
            [shot_pose(frame) for frame in range(10, 17)], self.available,
        )

        self.assertEqual(result["reason"], "release_candidate_below_knees_consistent_with_dribble")
        self.assertIsNone(withhold_identity_dependent_release(
            self.release, result,
        )["summary"]["strict_release_frame"])

    def test_jump_shot_and_rotated_side_view_use_the_same_body_relative_gate(self):
        reasons = []
        for angle in (0.0, 72.0):
            result = shot_action_gate(
                shot_track(angle, [-10.0, -25.0, -40.0, -55.0]), self.release,
                [shot_pose(10, angle)], self.available,
            )
            self.assertEqual(result["status"], "AVAILABLE")
            reasons.append(result["reason"])

        self.assertEqual(reasons, ["direct_ball_and_shot_action_evidence_sufficient"] * 2)

    def test_missing_knees_is_withheld_as_missing_evidence_not_dribbling(self):
        result = shot_action_gate(
            shot_track(0, [40.0, 30.0, 20.0]), self.release,
            [shot_pose(10, knees_visible=False)], self.available,
        )

        self.assertEqual(result, {
            "status": "WITHHELD", "reason": "shot_action_evidence_insufficient_pose",
        })

    def test_single_borderline_low_frame_is_inconclusive_not_called_dribbling(self):
        result = shot_action_gate(
            shot_track(0, [101.0, 90.0, 80.0, 70.0]), self.release,
            [shot_pose(frame) for frame in range(10, 14)], self.available,
        )

        self.assertEqual(result["reason"], "shot_action_low_release_evidence_inconclusive")

    def test_ordinary_high_release_passes_on_explicit_upward_flight(self):
        result = shot_action_gate(
            shot_track(0, [-10.0, -25.0, -40.0, -55.0]), self.release,
            [shot_pose(10)], self.available,
        )

        self.assertEqual(result["status"], "AVAILABLE")
        self.assertLessEqual(result["release_below_knee_body_spans"], 0)
        self.assertGreaterEqual(result["upward_flight_diameters"], 0.5)

    def test_drive_release_below_shoulders_is_outside_ordinary_shot_scope(self):
        result = shot_action_gate(
            shot_track(0, [40.0, 25.0, 10.0, -5.0]), self.release,
            [shot_pose(10)], self.available,
        )

        self.assertEqual(result, {
            "status": "WITHHELD",
            "reason": "release_candidate_below_shoulders_outside_ordinary_shot_scope",
            "release_below_shoulder_body_spans": 0.4,
        })

    def test_above_knee_horizontal_release_without_upward_evidence_is_withheld(self):
        identity = shot_track(0, [-10.0, -10.0, -10.0, -10.0])
        for index, item in enumerate(identity["track"]):
            item["center_x_px"] += 20.0 * index

        result = shot_action_gate(identity, self.release, [shot_pose(10)], self.available)

        self.assertEqual(result["reason"], "release_candidate_has_no_upward_shot_flight")

    def test_upward_gate_uses_same_physical_window_at_25_30_and_60_fps(self):
        for fps in (25.0, 30.0, 60.0):
            track = []
            for frame in range(round(0.5 * fps) + 1):
                sampled_time = (frame // 2) / 30.0 if fps == 60.0 else frame / fps
                item = observed(frame, 200.0)
                item.update(
                    center_y_px=190.0 - 100.0 * sampled_time,
                    timestamp=frame / fps,
                )
                track.append(item)
            release = {
                "summary": {"strict_release_frame": 0},
                "human_ball_release": {"fps": fps},
            }

            result = shot_action_gate(
                {"track": track}, release, [shot_pose(0)], self.available,
            )

            self.assertEqual(result["status"], "AVAILABLE", fps)

    def test_sustained_low_release_is_withheld_at_25_30_and_60_fps(self):
        for fps in (25.0, 30.0, 60.0):
            final_frame = round(0.3 * fps)
            identity = shot_track(0, [120.0] * (final_frame + 1))
            for frame, item in enumerate(identity["track"]):
                item["frame_index"] = frame
                item["timestamp"] = frame / fps
            release = {
                "summary": {"strict_release_frame": 0},
                "human_ball_release": {"fps": fps},
            }

            result = shot_action_gate(
                identity, release, [shot_pose(frame) for frame in range(final_frame + 1)],
                self.available,
            )

            self.assertEqual(
                result["reason"], "release_candidate_below_knees_consistent_with_dribble", fps,
            )

    def test_tracker_prefers_ball_scale_continuity_over_tiny_motion_distractor(self):
        anchor = candidate(0, 0.0, score=0.8, detector_score=0.9, size=20.0)
        steady = candidate(1, 10.0, score=0.8, detector_score=0.9, size=20.0)
        true_ball = candidate(2, 55.0, score=0.8, detector_score=1.0, size=20.0)
        tiny_distractor = candidate(2, 25.0, score=0.2, detector_score=0.5, size=6.0)
        pools = {0: [anchor], 1: [steady], 2: [true_ball, tiny_distractor], 3: []}
        trace = {
            0: {"xy": [0.0, 20.0], "visible": True},
            1: {"xy": [10.0, 20.0], "visible": True},
            2: {"xy": [20.0, 20.0], "visible": False},
            3: {"xy": [20.0, 20.0], "visible": True},
        }

        result, _ = build_identity({}, {"human_ball_release": {}}, pools, (0, anchor, 0, 30.0), trace)

        selected = {item["frame_index"]: item for item in result["track"]}
        self.assertEqual(selected[2]["observation_id"], true_ball.observation_id)

    def test_post_release_x1_ball_is_not_replaced_by_near_wrist_distractor(self):
        true_ball = [observed(frame, 40.0 + frame * 10.0) for frame in range(2, 5)]
        for item in true_ball:
            item["observation_id"] = f"true-ball-{item['frame_index']}"
        x1 = {"track": true_ball}
        anchor = candidate(5, 90.0, score=0.9, detector_score=0.9, size=10.0)
        pools = {
            frame: [candidate(frame, 0.0, sources=("rf_detr_medium",), size=4.0)]
            for frame in range(6)
        }
        pools[5] = [anchor]
        release = {
            "summary": {"last_likely_contact_frame": 1, "strict_release_frame": 2},
            "human_ball_release": {"contact_state_sequence": [
                {"frame": frame, "wrist": [0.0, 20.0]} for frame in range(6)
            ]},
        }

        result, detail = build_identity(
            x1, release, pools, (5, anchor, 2, 30.0), {5: {"xy": [90.0, 20.0], "visible": True}},
        )

        selected = {item["frame_index"]: item for item in result["track"]}
        self.assertEqual([selected[frame]["observation_id"] for frame in range(2, 5)], [
            item["observation_id"] for item in true_ball
        ])
        self.assertEqual([
            item["status"] for item in detail if 2 <= item["frame"] <= 4
        ], ["PRESERVED_X1_POST_RELEASE_DIRECT"] * 3)

    def test_pre_anchor_background_jump_is_repaired_only_by_supported_motion_candidate(self):
        pools = {frame: [candidate(frame, frame*10.0, score=.9, detector_score=.9)] for frame in range(6)}
        bad = observed(3, 200)
        bad['apparent_short_side_px'] = 2
        x1 = {'track': [bad, observed(4, 40)]}
        release = {'summary': {'last_likely_contact_frame': 2}, 'human_ball_release': {
            'contact_state_sequence': [{'frame': frame, 'wrist': [frame*10.0, 20]} for frame in range(6)]}}
        result, detail = build_identity(x1, release, pools, (5, pools[5][0], 2, 30), {5: {'xy':[50,20], 'visible':True}})
        selected = {row['frame_index']: row for row in result['track']}
        self.assertEqual(selected[3]['center_x_px'],30)
        self.assertTrue(any(row['status']=='DIRECT_MOTION_REPAIRED_PRE_ANCHOR' for row in detail))

    def test_product_interval_waits_until_ball_is_clear_of_both_moving_wrists(self):
        identity={'track':[observed(frame,frame*10) for frame in range(21)]}
        release={'summary':{'strict_release_frame':5,'release_epoch_frames':[4,5],'trusted_flight_frames':[6,20]}}
        poses=[]
        for frame in range(21):
            row=pose_frame(frame, left_wrist_x=frame*10 if frame<=6 else 55 if frame==7 else 0)
            row['pose']['keypoints'][10]=[-100,20]
            row['pose']['selection']='qualified_product_pose_context'
            poses.append(row)
        with patch('scripts.run_p_eye_product_v3.tf_gate',return_value={'status':'AVAILABLE'}):
            adjusted,detail=reconcile_release_pose_interval(identity,release,poses,{'status':'AVAILABLE'})
        self.assertEqual(adjusted['summary']['release_epoch_frames'],[6,8])
        self.assertEqual(detail['status'],'PRODUCT_TWO_WRIST_RELEASE_INTERVAL')
        self.assertEqual(release['summary']['release_epoch_frames'],[4,5])
        with patch('scripts.run_p_eye_product_v3.tf_gate',return_value={'status':'WITHHELD'}), patch('scripts.run_p_eye_product_v3.pose_pool_release_epoch',return_value=None):
            self.assertIs(reconcile_release_pose_interval(identity,release,poses,{'status':'AVAILABLE'})[0],release)

    def test_identity_redecode_cannot_erase_available_baseline(self):
        baseline_track = []
        for frame in range(11):
            item = observed(frame, frame * 10.0)
            item["raw_confidence"] = 0.9
            baseline_track.append(item)
        baseline_identity = {"track": baseline_track}
        baseline_release = {
            "human_ball_release": {"fps": 30.0},
            "summary": {"strict_release_frame": 0},
        }
        proposed_identity = {"track": []}
        proposed_release = {"summary": {"strict_release_frame": None}}

        identity, release, qualification, detail = preserve_available_identity_baseline(
            baseline_identity,
            baseline_release,
            proposed_identity,
            proposed_release,
            {"status": "WITHHELD", "reason": "missing_strict_release"},
        )

        self.assertIs(identity, baseline_identity)
        self.assertIs(release, baseline_release)
        self.assertEqual(qualification["status"], "AVAILABLE")
        self.assertEqual(detail["proposed_reason"], "missing_strict_release")

    def test_matching_epoch_cannot_drop_available_baseline_flight(self):
        track = []
        for frame in range(11):
            item = observed(frame, frame * 10.0)
            item["raw_confidence"] = 0.9
            track.append(item)
        baseline_identity = {"track": track}
        baseline_release = {
            "human_ball_release": {"fps": 30.0},
            "summary": {
                "strict_release_frame": 0,
                "release_epoch_frames": [0, 1],
                "trusted_flight_frames": [2, 10],
            },
        }
        proposed_release = {
            "summary": {
                "strict_release_frame": 0,
                "release_epoch_frames": [0, 1],
                "trusted_flight_frames": [None, None],
            },
        }

        identity, release, qualification, detail = preserve_available_identity_baseline(
            baseline_identity,
            baseline_release,
            {"track": track[:-1]},
            proposed_release,
            {"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient"},
        )

        self.assertIs(identity, baseline_identity)
        self.assertIs(release, baseline_release)
        self.assertEqual(qualification["status"], "AVAILABLE")
        self.assertEqual(detail["status"], "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2")

    def test_matching_epoch_does_not_preserve_discontinuous_baseline_flight(self):
        baseline_track = []
        for frame in range(11):
            if frame == 5:
                continue
            item = observed(frame, frame * 10.0)
            item["raw_confidence"] = 0.9
            baseline_track.append(item)
        proposed_identity = {"track": [observed(frame, frame * 10.0) for frame in range(10)]}
        proposed_release = {
            "summary": {
                "strict_release_frame": 0,
                "release_epoch_frames": [0, 1],
                "trusted_flight_frames": [None, None],
            },
        }

        identity, release, qualification, detail = preserve_available_identity_baseline(
            {"track": baseline_track},
            {
                "human_ball_release": {"fps": 30.0},
                "summary": {
                    "strict_release_frame": 0,
                    "release_epoch_frames": [0, 1],
                    "trusted_flight_frames": [2, 10],
                },
            },
            proposed_identity,
            proposed_release,
            {"status": "AVAILABLE", "reason": "direct_observation_evidence_sufficient"},
        )

        self.assertIs(identity, proposed_identity)
        self.assertIs(release, proposed_release)
        self.assertEqual(qualification["status"], "AVAILABLE")
        self.assertIsNone(detail)

    def test_reacquires_three_frame_multi_eye_continuation(self):
        identity = {"track": [observed(0, 0), observed(1, 5)]}
        x1 = {"track": [observed(frame, frame * 5) for frame in range(5)]}

        result, detail = extend_motion_consistent_x1_suffix(identity, x1)

        self.assertEqual([item["frame_index"] for item in result["track"]], [0, 1, 2, 3, 4])
        self.assertEqual([item["status"] for item in detail], ["X1_SUFFIX_REACQUIRED"] * 3)

    def test_does_not_reacquire_single_detector_tail(self):
        identity = {"track": [observed(0, 0), observed(1, 5)]}
        x1 = {"track": [observed(0, 0), observed(1, 5)] + [
            observed(frame, frame * 5, ("rf_detr_medium",)) for frame in range(2, 5)
        ]}

        result, detail = extend_motion_consistent_x1_suffix(identity, x1)

        self.assertEqual(len(result["track"]), 2)
        self.assertEqual(detail, [])

    def test_does_not_reacquire_identity_jump(self):
        identity = {"track": [observed(0, 0), observed(1, 5)]}
        x1 = {"track": [observed(0, 0), observed(1, 5)] + [
            observed(2, 300), observed(3, 305), observed(4, 310)
        ]}

        result, detail = extend_motion_consistent_x1_suffix(identity, x1)

        self.assertEqual(len(result["track"]), 2)
        self.assertEqual(detail, [])


class DualWristReleaseFallbackTests(unittest.TestCase):
    def setUp(self):
        positions = {5: 0, 6: 0, 7: 12, 8: 21, 9: 25, 10: 30, 11: 35, 12: 40}
        self.identity = {
            "track": [observed(frame, positions.get(frame, 0)) for frame in range(13)]
        }
        self.release = {"summary": {"strict_release_frame": 10}}
        self.poses = [pose_frame(frame) for frame in range(13)]

    def test_moves_late_release_after_direct_contact_and_separation(self):
        adjusted, detail = dual_wrist_release_fallback(
            self.identity, self.release, self.poses
        )

        self.assertEqual(adjusted["summary"]["strict_release_frame"], 7)
        self.assertEqual(adjusted["summary"]["release_epoch_frames"], [6, 7])
        self.assertEqual(detail["status"], "DUAL_WRIST_RELEASE_FALLBACK")

    def test_does_not_move_release_without_wrist_contact(self):
        poses = [pose_frame(frame, left_wrist_x=-50) for frame in range(13)]

        adjusted, detail = dual_wrist_release_fallback(
            self.identity, self.release, poses
        )

        self.assertIs(adjusted, self.release)
        self.assertIsNone(detail)

    def test_does_not_move_release_without_sustained_separation(self):
        identity = {
            "track": [observed(frame, 21 if frame == 8 else 0) for frame in range(13)]
        }

        adjusted, detail = dual_wrist_release_fallback(
            identity, self.release, self.poses
        )

        self.assertIs(adjusted, self.release)
        self.assertIsNone(detail)


class SupportedDisplayTrackTests(unittest.TestCase):
    release = {"summary": {"strict_release_frame": 1, "trusted_flight_frames": [2, 20]}}

    def test_recovers_weak_detection_between_two_direct_anchors(self):
        identity = {"track": [observed(0, 0), observed(2, 10)]}

        recovered, detail = recover_supported_display_track(
            identity, {1: [candidate(1, 5)]}, {"status": "AVAILABLE"}, self.release
        )

        self.assertEqual([item["frame_index"] for item in recovered], [1])
        self.assertEqual(recovered[0]["observation_type"], "DISPLAY_SUPPORTED_LOW_EVIDENCE")
        self.assertEqual(detail[0]["status"], "DISPLAY_LOW_EVIDENCE_BIDIRECTIONAL")

    def test_requires_qualified_identity(self):
        identity = {"track": [observed(0, 0), observed(2, 10)]}

        recovered, detail = recover_supported_display_track(
            identity, {1: [candidate(1, 5)]}, {"status": "WITHHELD"}, self.release
        )

        self.assertEqual(recovered, [])
        self.assertEqual(detail, [])

    def test_missing_trusted_flight_bounds_use_release_window(self):
        identity = {"track": [observed(0, 0), observed(2, 10)]}
        release = {"summary": {
            "strict_release_frame": 1,
            "trusted_flight_frames": [None, None],
        }}

        recovered, _ = recover_supported_display_track(
            identity, {1: [candidate(1, 5)]}, {"status": "AVAILABLE"}, release
        )

        self.assertEqual([item["frame_index"] for item in recovered], [1])

    def test_requires_three_consecutive_points_for_one_sided_suffix(self):
        identity = {"track": [observed(0, 0), observed(1, 5)]}

        two, _ = recover_supported_display_track(
            identity,
            {2: [candidate(2, 10)], 3: [candidate(3, 15)]},
            {"status": "AVAILABLE"},
            self.release,
        )
        three, _ = recover_supported_display_track(
            identity,
            {2: [candidate(2, 10)], 3: [candidate(3, 15)], 4: [candidate(4, 20)]},
            {"status": "AVAILABLE"},
            self.release,
        )

        self.assertEqual(two, [])
        self.assertEqual([item["frame_index"] for item in three], [2, 3, 4])

    def test_rejects_single_eye_candidate(self):
        identity = {"track": [observed(0, 0), observed(2, 10)]}

        recovered, _ = recover_supported_display_track(
            identity,
            {1: [candidate(1, 5, sources=("rf_detr_medium",))]},
            {"status": "AVAILABLE"},
            self.release,
        )

        self.assertEqual(recovered, [])

    def test_rejects_gap_outside_shot_lifecycle(self):
        identity = {"track": [observed(30, 0), observed(32, 10)]}

        recovered, _ = recover_supported_display_track(
            identity, {31: [candidate(31, 5)]}, {"status": "AVAILABLE"}, self.release
        )

        self.assertEqual(recovered, [])


class ProductFirstPassTests(unittest.TestCase):
    def test_reverse_bridge_requires_long_direct_flight_back_to_hand(self):
        release = {"human_ball_release": {"fps": 30.0}, "summary": {"strict_release_frame": 30}}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(0, 11)]
        pools = {}
        trace = {}
        for frame in range(0, 31):
            x = 0.0 if frame <= 10 else (frame - 10) * 10.0
            trace[frame] = {"xy": [x, 20.0], "visible": frame % 3 == 0}
            if frame <= 10 or frame >= 15:
                pools[frame] = [candidate(
                    frame, x, score=0.9 if frame == 30 else 0.2,
                    detector_score=0.9 if frame == 30 else 0.4,
                )]
        anchor = late_strong_flight_anchor(release, pools)

        bridged = reverse_correspondence_bridge(release, pools, frames, anchor, trace)

        self.assertEqual(bridged[1]["summary"]["strict_release_frame"], 11)
        self.assertEqual(bridged[2]["status"], "AVAILABLE")
        self.assertIsNone(reverse_correspondence_bridge(
            release, {frame: rows for frame, rows in pools.items() if frame < 25}, frames, anchor, trace,
        ))
        release["human_ball_release"]["release_pose"] = {"pose_only_frame": 80}
        self.assertIsNone(late_strong_flight_anchor(release, pools))

    def test_pose_gap_launch_requires_interruption_and_upward_strong_flight(self):
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 9)]
        for row in frames:
            for index in (5, 6, 11):
                row["pose"]["confidence"][index] = 0.9
        pools = {8: [candidate(8, 0.0, score=0.2, detector_score=0.4)]}
        for frame in (10, 11, 13, 14, 15):
            item = replace(
                candidate(frame, (frame - 8) * 10.0, score=0.9, detector_score=0.9),
                center_y=20.0 - (frame - 8) * 10.0,
            )
            pools[frame] = [item]

        anchor = pose_gap_launch_anchor(pools, frames, 20, 30.0)

        self.assertEqual(anchor[:3], (10, pools[10][0], 9))
        self.assertEqual(anchor[4], "pose_gap_launch")
        present = pose_frame(9)
        for index in (5, 6, 11):
            present["pose"]["confidence"][index] = 0.9
        self.assertIsNone(pose_gap_launch_anchor(pools, frames + [present], 20, 30.0))
        downward = {
            frame: [replace(item, center_y=20.0 + (frame - 8) * 10.0) for item in candidates]
            for frame, candidates in pools.items()
        }
        self.assertIsNone(pose_gap_launch_anchor(downward, frames, 20, 30.0))

    def test_tracker_device_can_be_selected_before_model_load(self):
        with (
            patch.dict("scripts.run_p_eye_product_v3.os.environ", {"P_EYE_TRACKER_DEVICE": "cpu"}),
            patch("scripts.run_p_eye_product_v3.torch.cuda.is_available", return_value=True),
        ):
            self.assertEqual(inference_devices(), ("0", "cpu"))

    def test_product_release_pose_bridges_only_hand_linked_strong_flight(self):
        pose = {"keypoints": [
            {"name": "left_wrist", "x": 0.0, "y": 20.0, "confidence": 0.9},
            {"name": "right_wrist", "x": 100.0, "y": 20.0, "confidence": 0.9},
        ]}
        moving = {
            frame: [candidate(frame, (frame - 39) * 10.0, score=0.9 if frame == 43 else 0.2)]
            for frame in range(39, 44)
        }
        anchor = product_release_pose_anchor(moving, 40, pose)
        self.assertEqual(anchor[:1], (43,))
        self.assertEqual(anchor[4], "product_release_pose_launch")

        static = {
            frame: [candidate(frame, 0.0, score=0.9 if frame == 43 else 0.2)]
            for frame in range(39, 44)
        }
        self.assertIsNone(product_release_pose_anchor(static, 40, pose))

    def test_product_release_pose_prefers_wrist_linked_path_and_nearby_strict_hint(self):
        pose = {"keypoints": [
            {"name": "left_wrist", "x": 0.0, "y": 20.0, "confidence": 0.9},
            {"name": "right_wrist", "x": 100.0, "y": 20.0, "confidence": 0.9},
        ]}
        pools = {
            frame: [
                candidate(frame, ({38: 98.0, 39: 102.0, 40: 100.0}.get(
                    frame, 100.0 + (frame - 40) * 14.0
                ))),
                candidate(frame, 125.0 + max(0, frame - 40) * 5.0, size=6.0),
            ]
            for frame in range(38, 44)
        }
        pools[43][0] = candidate(43, 142.0, score=0.9, detector_score=0.9)

        anchor = product_release_pose_anchor(
            pools, 43, pose, alternate_release_hint=40,
        )

        self.assertEqual(anchor[:3], (43, pools[43][0], 40))

    def test_product_release_pose_narrows_only_strong_wrist_linked_epoch(self):
        pose = {"keypoints": [
            {"name": "left_wrist", "x": 0.0, "y": 20.0, "confidence": 0.9},
        ]}
        track = []
        for frame, x in ((39, 0.0), (40, 10.0), (41, 20.0), (42, 30.0), (43, 40.0)):
            item = observed(frame, x)
            item.update({
                "is_strong_anchor": frame == 40,
                "raw_confidence": 0.9,
                "detector_score": 0.9,
            })
            track.append(item)
        release = {"summary": {"strict_release_frame": 40, "release_epoch_frames": [1, 40]}}
        bridged, detail = product_release_pose_epoch_bridge({"track": track}, release, 41, pose)
        self.assertEqual(bridged["summary"]["strict_release_frame"], 40)
        self.assertEqual(bridged["summary"]["release_epoch_frames"], [39, 40])
        self.assertEqual(detail["status"], "PRODUCT_RELEASE_POSE_EPOCH_BRIDGE")

        track[1]["is_strong_anchor"] = False
        self.assertIsNone(product_release_pose_epoch_bridge({"track": track}, release, 41, pose)[1])

    def test_product_release_pose_recovers_hint_minus_one_after_other_attempt_was_decoded(self):
        pose = {"keypoints": [
            {"name": "left_wrist", "x": 0.0, "y": 20.0, "confidence": 0.9},
        ]}
        track = []
        for frame in range(39, 46):
            item = observed(frame, 10.0 * (frame - 39))
            item.update({"is_strong_anchor": True, "raw_confidence": 0.9, "detector_score": 0.9})
            track.append(item)
        release = {"summary": {"strict_release_frame": 20, "release_epoch_frames": [19, 20]}}

        bridged, detail = product_release_pose_epoch_bridge({"track": track}, release, 43, pose)

        self.assertEqual(bridged["summary"]["strict_release_frame"], 42)
        self.assertEqual(detail["original_release_frame"], 20)
        self.assertEqual(detail["release_frame"], 42)

    def test_out_of_frame_flight_without_decoded_release_stays_withheld(self):
        pose = {"keypoints": [
            {"name": "right_wrist", "x": 100.0, "y": 20.0, "confidence": 0.9},
        ]}
        track = []
        for frame, x in ((73, 100.0), (74, 110.0), (75, 120.0), (76, 130.0)):
            item = observed(frame, x)
            item.update({"is_strong_anchor": True, "raw_confidence": 0.9, "detector_score": 0.9})
            track.append(item)
        release = {"summary": {"strict_release_frame": None, "release_epoch_frames": [None, None]}}

        bridged, detail = product_release_pose_epoch_bridge({"track": track}, release, 78, pose)

        self.assertIsNone(detail)
        self.assertIsNone(bridged["summary"]["strict_release_frame"])

    def test_pose_sidecar_recovers_only_consecutive_strong_hand_anchor(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 45, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=20.0) for frame in (42, 43)]
        pools = {frame: [candidate(frame, x, score=0.9)] for frame, x in ((42, 20.0), (43, 25.0))}

        anchor = pose_sidecar_anchor(release, pools, frames)
        self.assertEqual(anchor[:1], (42,))
        self.assertIsNone(pose_sidecar_anchor(release, {42: pools[42]}, frames))
        self.assertIsNone(pose_sidecar_anchor(release, {
            42: [candidate(42, 20.0, score=0.3)], 43: pools[43]
        }, frames))

    def test_pose_sidecar_accepts_only_release_aligned_direct_sequence(self):
        release = {
            "human_ball_release": {
                "fps": 30.0,
                "release_pose": {"pose_only_frame": 45, "shooting_side": "left"},
            },
            "summary": {
                "strict_release_frame": 46,
                "trusted_flight_status": "AVAILABLE",
                "trusted_flight_point_count": 15,
            },
        }
        frames = [pose_frame(frame, left_wrist_x=20.0) for frame in range(40, 46)]
        pools = {
            frame: [candidate(frame, 20.0, score=0.2, sources=("rf_detr_medium", "rf_detr_large"))]
            for frame in range(40, 46)
        }
        pools[42] = [candidate(
            42, 20.0, score=0.2,
            sources=("rf_detr_medium", "rf_detr_large"), detector_score=0.8,
        )]

        anchor = pose_sidecar_anchor(release, pools, frames)
        self.assertEqual(anchor[:1], (45,))

        release["summary"]["strict_release_frame"] = 79
        self.assertIsNone(pose_sidecar_anchor(release, pools, frames))

        release["summary"]["strict_release_frame"] = 46
        pools[44] = [candidate(
            44, 44.0, score=0.2,
            sources=("rf_detr_medium", "rf_detr_large"), detector_score=0.8,
        )]
        self.assertIsNone(pose_sidecar_anchor(release, pools, frames))

    def test_pose_sidecar_uses_strong_strict_release_when_legacy_flight_count_is_empty(self):
        release = {
            "human_ball_release": {
                "fps": 30.0,
                "release_pose": {"pose_only_frame": 45, "shooting_side": "left"},
            },
            "summary": {
                "strict_release_frame": 46,
                "trusted_flight_status": "AVAILABLE",
                "trusted_flight_point_count": 0,
            },
        }
        frames = [pose_frame(frame, left_wrist_x=20.0) for frame in range(40, 47)]
        pools = {
            frame: [candidate(
                frame, 20.0, score=0.2,
                sources=("rf_detr_medium", "rf_detr_large"), detector_score=0.8,
            )]
            for frame in range(40, 46)
        }
        self.assertIsNone(pose_sidecar_anchor(release, pools, frames))

        pools[46] = [candidate(
            46, 24.0, score=0.9,
            sources=("current_general_ball", "rf_detr_medium"), detector_score=0.9,
        )]
        self.assertEqual(pose_sidecar_anchor(release, pools, frames)[:1], (46,))

    def test_pose_sidecar_uses_corroborated_temporal_launch_without_lowering_strong_gate(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 9, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 13)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(5, 9)
        }
        pools.update({
            9: [candidate(9, 10.0, score=0.2, detector_score=0.4)],
            10: [candidate(10, 20.0, score=0.2, detector_score=0.4)],
            11: [candidate(11, 30.0, score=0.48, detector_score=0.85)],
        })

        anchor = pose_sidecar_anchor(release, pools, frames)

        self.assertEqual(anchor[0], 9)
        self.assertEqual(anchor[4], "pose_sidecar_temporal_launch")

    def test_pose_sidecar_rejects_temporal_launch_without_high_evidence_endpoint(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 9, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 13)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(5, 9)
        }
        pools.update({
            9: [candidate(9, 10.0, score=0.2, detector_score=0.4)],
            10: [candidate(10, 20.0, score=0.2, detector_score=0.4)],
            11: [candidate(11, 30.0, score=0.44, detector_score=0.74)],
        })

        self.assertIsNone(pose_sidecar_anchor(release, pools, frames))

    def test_pose_sidecar_reacquires_after_one_bad_candidate_frame(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 9, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 16)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(5, 9)
        }
        pools.update({
            9: [candidate(9, 10.0, score=0.2, detector_score=0.4)],
            10: [candidate(10, 20.0, score=0.2, detector_score=0.4)],
            11: [candidate(11, 30.0, score=0.2, detector_score=0.4)],
            12: [candidate(12, 25.0, score=0.2, detector_score=0.4)],
            13: [candidate(13, 50.0, score=0.2, detector_score=0.4)],
            14: [candidate(14, 60.0, score=0.48, detector_score=0.85)],
        })

        anchor = pose_sidecar_anchor(release, pools, frames, release_hint=9)

        self.assertEqual(anchor[0], 9)
        self.assertEqual(anchor[4], "pose_sidecar_temporal_launch")

    def test_pose_sidecar_uses_candidate_frame_after_initial_gap(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 9, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 15)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(5, 9)
        }
        pools.update({
            10: [candidate(10, 10.0, score=0.2, detector_score=0.4)],
            11: [candidate(11, 20.0, score=0.2, detector_score=0.4)],
            12: [candidate(12, 30.0, score=0.48, detector_score=0.85)],
        })

        anchor = pose_sidecar_anchor(release, pools, frames)

        self.assertEqual(anchor[0], 10)
        self.assertEqual(anchor[1].frame_index, 10)
        self.assertEqual(anchor[4], "pose_sidecar_temporal_launch")

    def test_pose_sidecar_tries_second_hand_linked_contact_candidate(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 9, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 13)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(5, 8)
        }
        pools[8] = [
            candidate(8, 0.0, score=0.2, detector_score=0.5),
            candidate(8, 20.0, score=0.2, detector_score=0.5),
        ]
        pools.update({
            9: [candidate(9, 30.0, score=0.2, detector_score=0.4)],
            10: [candidate(10, 40.0, score=0.2, detector_score=0.4)],
            11: [candidate(11, 50.0, score=0.48, detector_score=0.85)],
        })

        anchor = pose_sidecar_anchor(release, pools, frames)

        self.assertEqual(anchor[0], 9)
        self.assertEqual(anchor[4], "pose_sidecar_temporal_launch")

    def test_pose_sidecar_searches_between_disagreeing_release_events(self):
        release = {
            "human_ball_release": {
                "fps": 30.0,
                "release_pose": {"pose_only_frame": 20, "shooting_side": "left"},
            },
            "summary": {"strict_release_frame": 9},
        }
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 25)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(9, 13)
        }
        pools.update({
            13: [candidate(13, 10.0, score=0.2, detector_score=0.4)],
            14: [candidate(14, 20.0, score=0.2, detector_score=0.4)],
            15: [candidate(15, 30.0, score=0.48, detector_score=0.85)],
        })

        anchor = pose_sidecar_anchor(release, pools, frames)

        self.assertEqual(anchor[0], 13)
        self.assertEqual(anchor[4], "pose_sidecar_temporal_launch")

    def test_pose_sidecar_uses_product_release_only_as_temporal_search_hint(self):
        release = {"human_ball_release": {
            "fps": 30.0,
            "release_pose": {"pose_only_frame": 30, "shooting_side": "left"},
        }}
        frames = [pose_frame(frame, left_wrist_x=0.0) for frame in range(5, 35)]
        pools = {
            frame: [candidate(frame, 0.0, score=0.2, detector_score=0.5)]
            for frame in range(5, 9)
        }
        pools.update({
            9: [candidate(9, 10.0, score=0.2, detector_score=0.4)],
            10: [candidate(10, 20.0, score=0.2, detector_score=0.4)],
            11: [candidate(11, 30.0, score=0.48, detector_score=0.85)],
        })

        anchor = pose_sidecar_anchor(release, pools, frames, release_hint=9)

        self.assertEqual(anchor[0], 9)
        self.assertEqual(anchor[4], "pose_sidecar_temporal_launch")

    def test_insufficient_pose_is_withheld_instead_of_crashing(self):
        release = withheld_human_ball_release(30.0, "pose unavailable")

        self.assertEqual(release["strict_release"]["status"], "insufficient_data")
        self.assertIsNone(release["strict_release"]["frame"])
        self.assertIsNone(automatic_anchor({}, {"human_ball_release": release}, {}))

    def test_stop_after_x2_omits_research_only_x3_and_x4(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = root / "benchmark"
            benchmark.mkdir()
            (benchmark / "canonical_manifest.json").write_text(json.dumps({
                "benchmark_id": "PRODUCT_TEST",
                "source_video_sha256": "abc",
            }), encoding="utf-8")
            output = io.StringIO()
            with patch.object(sys, "argv", [
                "run_p_eye_frozen_first_pass.py",
                "--benchmark", str(benchmark),
                "--output-dir", str(root / "output"),
                "--x2-3-a2", "--stop-after-x2", "--dry-run", "--product-spatial-grouping",
            ]), contextlib.redirect_stdout(output):
                frozen_first_pass_main()

        plan = output.getvalue()
        self.assertIn("stop-after-x2 plan complete", plan)
        self.assertNotIn("x3_7_state_aware", plan)
        self.assertNotIn("x4_7_trajectory", plan)
        self.assertIn("--product-spatial-grouping", plan)

    def test_resume_cannot_mix_product_grouping_with_frozen_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "canonical_manifest.json").write_text(json.dumps({
                "benchmark_id": "TEST", "source_video_sha256": "abc",
            }), encoding="utf-8")
            (root / "FIRST_PASS_RUN_STATE.json").write_text(json.dumps({
                "benchmark_id": "TEST", "source_video_sha256": "abc", "method_identifier": "OLD_METHOD",
            }), encoding="utf-8")
            with patch.object(sys, "argv", ["first_pass", "--benchmark", str(root),
                                           "--output-dir", str(root), "--resume", "--product-spatial-grouping"]):
                with self.assertRaisesRegex(RuntimeError, "different fusion method"):
                    frozen_first_pass_main()

if __name__ == "__main__":
    unittest.main()
