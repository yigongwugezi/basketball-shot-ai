from __future__ import annotations

import unittest

from backend.p_eye_release_bridge import (
    fusion_track_to_human_ball_points,
    release_epoch_from_human_ball,
    select_trusted_flight_candidate,
    trusted_flight_identity_evidence,
)


def item(
    frame: int,
    observation_type: str = "OBSERVED_MULTI_EYE",
    *,
    fps: float = 30.0,
) -> dict:
    return {
        "frame_index": frame,
        "timestamp": frame / fps,
        "observation_type": observation_type,
        "center_x_px": 100.0 + frame * 5,
        "center_y_px": 200.0 - frame * 5,
        "bbox_xyxy": [90.0 + frame, 190.0 - frame, 110.0 + frame, 210.0 - frame],
        "apparent_short_side_px": 20.0,
    "raw_confidence": 0.8,
        "detector_score": 0.3,
        "local_fusion_score": 0.62,
        "path_conditioned_score": 2.0,
        "sources": ["a", "b"],
        "is_strong_anchor": frame % 2 == 0,
    }


class PEyeReleaseBridgeTest(unittest.TestCase):
    def test_status_and_provenance_are_preserved(self) -> None:
        payload = {
            "track": [
                item(0),
                item(1, "AMBIGUOUS"),
                item(2, "INTERPOLATED"),
            ]
        }
        points = fusion_track_to_human_ball_points(payload)
        self.assertEqual(
            [point["ball_status"] for point in points],
            ["DETECTED", "AMBIGUOUS", "INTERPOLATED"],
        )
        self.assertAlmostEqual(points[0]["confidence"], 0.62)
        self.assertEqual(points[2]["confidence"], 0.0)
        self.assertIn(
            "p_eye_x1_temporal_identity_fusion_v0_1",
            points[0]["provenance"],
        )

    def test_missing_fusion_frame_remains_missing(self) -> None:
        payload = {"track": [item(0), item(2)]}
        points = fusion_track_to_human_ball_points(
            payload,
            start_frame=0,
            end_frame=2,
        )
        self.assertEqual(points[1]["ball_status"], "MISSING")
        self.assertIsNone(points[1]["center"])

    def test_release_epoch_is_interval_not_single_frame(self) -> None:
        payload = {"track": [item(frame) for frame in range(20)]}
        human_ball = {
            "supporting_evidence": {"last_likely_contact_frame": 8},
            "strict_release": {"frame": 10, "status": "ok"},
        }
        epoch = release_epoch_from_human_ball(human_ball, payload)
        self.assertEqual(epoch["status"], "INTERVAL")
        self.assertEqual(epoch["lower_frame"], 8)
        self.assertEqual(epoch["upper_frame"], 10)
        self.assertAlmostEqual(epoch["uncertainty_ms"], 2 / 30 * 1000)

    def test_trusted_flight_uses_direct_observations_only(self) -> None:
        track = [item(frame) for frame in range(40)]
        track[14] = item(14, "AMBIGUOUS")
        track[18] = item(18, "INTERPOLATED")
        payload = {"track": track}

        trusted = select_trusted_flight_candidate(payload, 10)
        self.assertEqual(trusted["status"], "AVAILABLE")
        self.assertEqual(trusted["start_frame"], 11)
        self.assertLessEqual(trusted["temporal_span_ms"], 500.0001)
        self.assertNotIn(14, trusted["frames"])
        self.assertNotIn(18, trusted["frames"])
        self.assertEqual(trusted["excluded_post_release"]["ambiguous"], 1)
        self.assertEqual(trusted["excluded_post_release"]["interpolated"], 1)
        self.assertGreaterEqual(trusted["point_count"], 10)

    def test_trusted_flight_abstains_without_strict_release(self) -> None:
        payload = {"track": [item(frame) for frame in range(40)]}
        trusted = select_trusted_flight_candidate(payload, None)
        self.assertEqual(trusted["status"], "INSUFFICIENT_DATA")
        self.assertEqual(trusted["point_count"], 0)

    def test_trusted_flight_withholds_static_direct_trace(self) -> None:
        track = [item(frame) for frame in range(40)]
        for row in track:
            row["center_x_px"] = 100.0
            row["center_y_px"] = 200.0
        trusted = select_trusted_flight_candidate({"track": track}, 10)
        self.assertEqual(trusted["status"], "WITHHELD")
        self.assertEqual(trusted["identity_evidence"]["reason"], "static_or_background_track_has_no_sufficient_direct_ball_evidence")

    def test_trusted_flight_withholds_pair_050_shaped_identity_zigzag(self) -> None:
        centers = [
            (177.85, 157.81), (158.59, 167.69), (141.99, 168.66),
            (151.82, 157.67), (113.25, 181.06), (99.72, 173.71),
            (99.75, 163.73), (85.30, 158.55), (53.42, 155.72),
            (48.10, 155.58),
        ]
        rows = []
        for frame, (x, y) in enumerate(centers, 11):
            row = item(frame)
            row.update(center_x_px=x, center_y_px=y, raw_confidence=0.8)
            rows.append(row)

        evidence = trusted_flight_identity_evidence(rows)

        self.assertEqual(evidence["status"], "WITHHELD")
        self.assertEqual(
            evidence["reason"],
            "direct_flight_has_repeated_abrupt_direction_reversals",
        )


if __name__ == "__main__":
    unittest.main()


class PEyeReleaseBridgeV01SearchTest(unittest.TestCase):
    def test_release_search_expands_frozen_window_until_full_track(self) -> None:
        from backend.p_eye_release_bridge import _release_search_windows

        windows = _release_search_windows(0, 134, 119)
        self.assertEqual(windows[0], (101, 134))
        self.assertIn((83, 134), windows)
        self.assertEqual(windows[-1], (0, 134))

    def test_adaptive_search_recovers_contact_before_original_window(self) -> None:
        import sys
        import types
        import numpy as np
        from unittest.mock import patch
        from backend.p_eye_release_bridge import build_human_ball_release_from_fused_track

        fake = types.ModuleType("reference_v1.human_ball")

        def build_relations(rows, track, shooting_side, pose_key):
            return [
                {
                    "frame": point["frame"],
                    "ball_status": point["ball_status"],
                    "wrist_ball_distance_diameters": abs(point["frame"] - 45) / 10.0,
                }
                for point in track
            ]

        def decode_contact_states(relations):
            frames = {item["frame"] for item in relations}
            states = []
            valid = 45 in frames and 48 in frames
            for relation in relations:
                frame = relation["frame"]
                state = dict(relation)
                state["contact_state"] = (
                    "LIKELY_CONTACT" if valid and frame == 45 else
                    "SEPARATING" if valid and 46 <= frame <= 48 else
                    "UNKNOWN"
                )
                states.append(state)
            strict = {
                "frame": 48 if valid else None,
                "status": "ok" if valid else "insufficient_data",
            }
            return states, strict

        def find_ball_rise(states):
            return 46 if any(item["contact_state"] == "LIKELY_CONTACT" for item in states) else None

        fake.build_relations = build_relations
        fake.decode_contact_states = decode_contact_states
        fake.find_ball_rise = find_ball_rise

        rows = [{"frame_index": frame} for frame in range(100)]
        signals = [
            {
                "frame_index": frame,
                "left_elbow": 0.0,
                "left_wrist_height": 0.0,
                "right_elbow": 0.0,
                "right_wrist_height": 0.0,
            }
            for frame in range(100)
        ]
        fusion = {"track": [item(frame) for frame in range(100)]}
        release_score = np.linspace(0.0, 1.0, 100)

        with patch.dict(sys.modules, {"reference_v1.human_ball": fake}):
            result = build_human_ball_release_from_fused_track(
                rows,
                signals,
                "left",
                "analysis_pose",
                70,
                release_score,
                30.0,
                fusion,
            )

        self.assertEqual(result["release_search"]["selected_expansion_level"], 1)
        self.assertEqual(result["supporting_evidence"]["last_likely_contact_frame"], 45)
        self.assertEqual(result["strict_release"]["frame"], 48)
        self.assertIn("pose_centered_window_required_expansion", result["uncertainty"])


class PEyeReleaseBridgeV02ArmPolicyTest(unittest.TestCase):
    def test_valid_pose_preferred_arm_is_not_replaced_by_closer_off_hand(self) -> None:
        import sys
        import types
        import numpy as np
        from unittest.mock import patch
        from backend.p_eye_release_bridge import build_human_ball_release_from_fused_track

        fake = types.ModuleType("reference_v1.human_ball")

        def build_relations(rows, track, shooting_side, pose_key):
            # Both arms form a decoder-valid epoch. The off-hand is deliberately
            # made geometrically closer so the old symmetric arbitration would
            # choose it. V0.2 must retain the valid pose-preferred arm.
            minimum = 0.8 if shooting_side == "left" else 0.2
            contact = 40 if shooting_side == "left" else 30
            return [
                {
                    "frame": point["frame"],
                    "ball_status": point["ball_status"],
                    "wrist_ball_distance_diameters": minimum + abs(point["frame"] - contact) / 10.0,
                    "_contact": contact,
                }
                for point in track
            ]

        def decode_contact_states(relations):
            contact = relations[0]["_contact"] if relations else None
            states = []
            frames = {item["frame"] for item in relations}
            valid = contact in frames and contact + 2 in frames
            for relation in relations:
                frame = relation["frame"]
                state = {k: v for k, v in relation.items() if k != "_contact"}
                state["contact_state"] = (
                    "LIKELY_CONTACT" if valid and frame == contact else
                    "SEPARATING" if valid and contact < frame <= contact + 2 else
                    "UNKNOWN"
                )
                states.append(state)
            return states, {
                "frame": contact + 2 if valid else None,
                "status": "ok" if valid else "insufficient_data",
            }

        def find_ball_rise(states):
            contacts = [item["frame"] for item in states if item["contact_state"] == "LIKELY_CONTACT"]
            return contacts[0] + 1 if contacts else None

        fake.build_relations = build_relations
        fake.decode_contact_states = decode_contact_states
        fake.find_ball_rise = find_ball_rise

        rows = [{"frame_index": frame} for frame in range(80)]
        signals = [
            {
                "frame_index": frame,
                "left_elbow": 0.0,
                "left_wrist_height": 0.0,
                "right_elbow": 0.0,
                "right_wrist_height": 0.0,
            }
            for frame in range(80)
        ]
        fusion = {"track": [item(frame) for frame in range(80)]}
        release_score = np.linspace(0.0, 1.0, 80)

        with patch.dict(sys.modules, {"reference_v1.human_ball": fake}):
            result = build_human_ball_release_from_fused_track(
                rows,
                signals,
                "left",
                "analysis_pose",
                45,
                release_score,
                30.0,
                fusion,
            )

        self.assertEqual(result["release_search"]["selected_side"], "left")
        self.assertEqual(result["supporting_evidence"]["last_likely_contact_frame"], 40)
        self.assertEqual(result["strict_release"]["frame"], 42)
        self.assertNotIn("human_ball_opposite_arm_rescue", result["uncertainty"])
