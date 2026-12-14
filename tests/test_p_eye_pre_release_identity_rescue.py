import copy
import unittest

from backend.p_eye_pre_release_identity_rescue import (
    _Path,
    rescued_identity,
    rescue_trigger,
    search_hypotheses,
    static_locus_risk,
    wrist_track_from_x2,
)
from backend.p_eye_state_aware_fusion import Candidate, _Hypothesis, build_candidates


def candidate(frame, name, x, y, selected=False):
    return Candidate(frame, frame / 30, name, x, y, 10.0, 0.8, 0.9, ("a", "b"), 0.8, 0.8, selected, selected)


def fixture(frames=8):
    track, diagnostics, sequence = [], [], []
    for frame in range(frames):
        track.append({"frame_index": frame, "timestamp": frame / 30, "observation_id": f"s{frame}", "observation_type": "OBSERVED_MULTI_EYE", "center_x_px": 100.0, "center_y_px": 100.0, "apparent_short_side_px": 10.0, "sources": ["a", "b"], "is_strong_anchor": True})
        diagnostics.append({"frame_index": frame, "candidates": [
            {"observation_id": f"s{frame}", "center_x_px": 100.0, "center_y_px": 100.0, "short_side_px": 10.0, "raw_confidence": 0.9, "detector_score": 0.95, "sources": ["a", "b"], "forward_support": 0.9, "backward_support": 0.9},
            {"observation_id": f"a{frame}", "center_x_px": float(frame), "center_y_px": 0.0, "short_side_px": 10.0, "raw_confidence": 0.8, "detector_score": 0.9, "sources": ["a", "b"], "forward_support": 0.8, "backward_support": 0.8},
        ]})
        sequence.append({"frame": frame, "wrist": [float(frame), 0.0], "elbow": [0.0, 1.0], "shoulder": [0.0, 2.0], "ball_confidence": 0.8, "evidence_reliability": 0.7})
    x1 = {"benchmark_id": "T", "source_video_sha256": "h", "track": track, "diagnostics": diagnostics, "summary": {"selected_observed_frames": frames}}
    x2 = {"human_ball_release": {"fps": 30.0, "strict_release": {"frame": None, "status": "insufficient_data"}, "contact_state_coverage": 0.0, "supporting_evidence": {"last_likely_contact_frame": None}, "release_search": {"selected_side": "left", "pose_preferred_side": "left"}, "release_pose": {"pose_only_frame": frames // 2}, "contact_state_sequence": sequence}, "summary": {"strict_release_status": "insufficient_data", "pose_only_release_frame": frames // 2}}
    return x1, x2


class PreReleaseIdentityRescueTest(unittest.TestCase):
    def test_does_not_trigger_when_baseline_release_exists(self):
        x1, x2 = fixture()
        x2["human_ball_release"]["strict_release"] = {"frame": 4, "status": "ok"}
        self.assertFalse(rescue_trigger(x1, x2, build_candidates(x1))[0])

    def test_missing_pose_preserves_x1(self):
        x1, x2 = fixture()
        x2["human_ball_release"]["contact_state_sequence"] = []
        self.assertEqual(rescue_trigger(x1, x2, build_candidates(x1))[1], "pose_wrist_unavailable")

    def test_missing_alternative_preserves_x1(self):
        x1, x2 = fixture()
        for item in x1["diagnostics"]:
            item["candidates"] = item["candidates"][:1]
        self.assertEqual(rescue_trigger(x1, x2, build_candidates(x1))[1], "no_multiframe_human_ball_alternative")

    def test_single_near_frame_does_not_trigger(self):
        x1, x2 = fixture()
        for item in x1["diagnostics"]:
            if item["frame_index"] != 3:
                item["candidates"] = item["candidates"][:1]
        self.assertEqual(rescue_trigger(x1, x2, build_candidates(x1))[1], "no_multiframe_human_ball_alternative")

    def test_teleport_edge_is_not_in_a_hypothesis(self):
        x1, x2 = fixture(6)
        pools = {frame: [candidate(frame, f"s{frame}", 100, 100, True)] for frame in range(6)}
        pools[2].append(candidate(2, "near_before", 2, 0))
        pools[3].append(candidate(3, "teleport_after", 1000, 0))
        paths = search_hypotheses(x1, x2, pools, "A2")
        for path in paths:
            ids = [item.observation_id for item in path.candidates]
            self.assertFalse("near_before" in ids and "teleport_after" in ids)

    def test_static_interaction_is_not_vetoed(self):
        near = [candidate(frame, f"n{frame}", 0, 0) for frame in range(5)]
        far = [candidate(frame, f"f{frame}", 100, 100) for frame in range(5)]
        wrists = {frame: (0.0, 0.0) for frame in range(5)}
        self.assertLess(static_locus_risk(near, wrists), static_locus_risk(far, wrists))

    def test_preferred_arm_is_selected(self):
        _, x2 = fixture()
        self.assertEqual(wrist_track_from_x2(x2)[0], "left")

    def test_opposite_arm_is_not_used_without_preferred_evidence(self):
        x1, x2 = fixture()
        for item in x2["human_ball_release"]["contact_state_sequence"]:
            item.pop("wrist")
            item["opposite_wrist"] = [0.0, 0.0]
        self.assertEqual(rescue_trigger(x1, x2, build_candidates(x1))[1], "pose_wrist_unavailable")

    def test_rescued_frames_have_direct_provenance(self):
        x1, x2 = fixture()
        selected = candidate(3, "a3", 3, 0)
        hypothesis = _Hypothesis(1.0, [selected], last_observation=selected)
        path = _Path(1.0, [selected], hypothesis, 1.0, 1.0, 1.0, 0.5)
        output = rescued_identity(x1, path, {3: (3.0, 0.0)}, "test", {"selected_side": "left"}, "A3", 1)
        record = output["x2_3_identity_rescue"]["rescued_frames"][0]
        self.assertEqual(record["observation_provenance"], "DIRECT_X1_CLUSTERED_CANDIDATE")
        self.assertFalse(record["interpolated"])

    def test_original_first_pass_payload_is_not_mutated(self):
        x1, _ = fixture()
        original = copy.deepcopy(x1)
        selected = candidate(3, "a3", 3, 0)
        path = _Path(1.0, [selected], _Hypothesis(1.0, [selected], last_observation=selected))
        rescued_identity(x1, path, {3: (3.0, 0.0)}, "test", {"selected_side": "left"}, "A3", 1)
        self.assertEqual(x1, original)


if __name__ == "__main__":
    unittest.main()
