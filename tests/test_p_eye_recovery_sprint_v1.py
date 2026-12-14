import unittest

from backend.p_eye_release_bridge import trusted_flight_identity_evidence
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate


def identity(rows):
    return rows


def observed(frame, x, confidence=0.8, sources=None, fps=30.0):
    return {
        "frame_index": frame,
        "timestamp": frame / fps,
        "center_x_px": x,
        "center_y_px": 10.0,
        "apparent_short_side_px": 10.0,
        "raw_confidence": confidence,
        "sources": sources or ["eye_a"],
        "observation_type": "OBSERVED_MULTI_EYE",
    }


class RecoverySprintGateTest(unittest.TestCase):
    def test_tf_gate_uses_the_same_physical_window_at_25_30_and_60_fps(self):
        results = {}
        for fps in (25.0, 30.0, 60.0):
            rows = []
            for frame in range(1, int(fps) + 1):
                time = frame / fps
                # 60 fps source has the same near-duplicate two-frame cadence.
                sampled_time = (frame // 2) / 30.0 if fps == 60.0 else time
                rows.append(observed(frame, sampled_time * 60.0, sources=["eye_a", "eye_b"], fps=fps))
            results[fps] = tf_gate(
                {"track": rows},
                {"summary": {"strict_release_frame": 0}, "human_ball_release": {"fps": fps}},
            )

        self.assertEqual({"AVAILABLE"}, {result["status"] for result in results.values()})
        self.assertGreater(results[60.0]["early_motion_diameters"], 1.25)

    def test_tf_gate_does_not_promote_interpolation_to_direct_flight(self):
        rows = [observed(frame, frame * 20.0, sources=["eye_a", "eye_b"]) for frame in range(11, 21)]
        for row in rows:
            row["observation_type"] = "INTERPOLATED"

        result = tf_gate(
            {"track": rows}, {"summary": {"strict_release_frame": 10}}
        )

        self.assertEqual("WITHHELD", result["status"])
        self.assertEqual("insufficient_direct_early_flight_observations", result["reason"])
        self.assertEqual(0, result["direct_count"])

    def test_tf_gate_keeps_static_background_withheld_at_60_fps(self):
        rows = [observed(frame, 10.0, sources=["eye_a", "eye_b"], fps=60.0) for frame in range(1, 31)]

        result = tf_gate(
            {"track": rows},
            {"summary": {"strict_release_frame": 0}, "human_ball_release": {"fps": 60.0}},
        )

        self.assertEqual("WITHHELD", result["status"])
        self.assertEqual("static_or_background_track_has_no_sufficient_direct_ball_evidence", result["reason"])

    def test_tf_gate_keeps_reversing_dribble_withheld(self):
        rows = [
            observed(frame, 10.0 + (30.0 if frame % 2 else 0.0), sources=["eye_a", "eye_b"])
            for frame in range(1, 11)
        ]

        result = tf_gate({"track": rows}, {"summary": {"strict_release_frame": 0}})

        self.assertEqual("WITHHELD", result["status"])
        self.assertEqual("direct_flight_has_repeated_abrupt_direction_reversals", result["reason"])

    def test_tf_gate_keeps_hard_cut_ambiguous_tail_withheld(self):
        rows = [observed(frame, frame * 30.0) for frame in range(1, 11)]
        for row in rows[2:]:
            row["observation_type"] = "AMBIGUOUS"

        result = tf_gate({"track": rows}, {"summary": {"strict_release_frame": 0}})

        self.assertEqual("WITHHELD", result["status"])
        self.assertEqual("insufficient_direct_early_flight_observations", result["reason"])

    def test_tf_gate_keeps_short_video_withheld(self):
        rows = [observed(frame, frame * 30.0) for frame in range(1, 3)]

        result = tf_gate({"track": rows}, {"summary": {"strict_release_frame": 0}})

        self.assertEqual("WITHHELD", result["status"])
        self.assertEqual("insufficient_direct_early_flight_observations", result["reason"])

    def test_withholds_static_trajectory_even_when_detector_confident(self):
        rows = [observed(frame, 10.0 + frame * .1) for frame in range(11, 21)]
        result = trusted_flight_identity_evidence(identity(rows))
        self.assertEqual("WITHHELD", result["status"])

    def test_accepts_moving_direct_early_flight_evidence(self):
        rows = [observed(frame, 10.0 + frame * 4.0) for frame in range(11, 21)]
        result = trusted_flight_identity_evidence(identity(rows))
        self.assertEqual("AVAILABLE", result["status"])

    def test_accepts_high_confidence_multi_eye_shallow_arc(self):
        rows = [
            observed(frame, frame * 1.67, sources=["eye_a", "eye_b", "eye_c"])
            for frame in range(11, 21)
        ]
        result = trusted_flight_identity_evidence(identity(rows))
        self.assertEqual("AVAILABLE", result["status"])
        self.assertEqual(1.0, result["early_multi_eye_fraction"])

    def test_withholds_single_eye_shallow_motion_even_when_confident(self):
        rows = [observed(frame, frame * 1.67) for frame in range(11, 21)]
        result = trusted_flight_identity_evidence(identity(rows))
        self.assertEqual("WITHHELD", result["status"])


if __name__ == "__main__":
    unittest.main()
