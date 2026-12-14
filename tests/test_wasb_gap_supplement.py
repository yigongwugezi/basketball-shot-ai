import copy
import unittest

from scripts.ablate_wasb_identity_gaps import gap_windows, supplement
from backend.p_eye_release_bridge import _point_status, _direct_post_release_observations
from scripts.ablate_direct_observation_contradictions import contradiction_plan, demote


def row(frame, kind="OBSERVED_SINGLE_EYE"):
    return {"frame_index": frame, "center_x_px": frame * 10., "center_y_px": 10.,
            "timestamp": frame / 30,
            "observation_type": kind, "observation_id": f"f{frame}:old", "apparent_short_side_px": 4.}


class GapSupplementTest(unittest.TestCase):
    def setUp(self):
        self.identity = {"track": [row(0), row(1, "AMBIGUOUS"), row(2)]}

    def apply(self, proposals):
        return supplement(self.identity, gap_windows(self.identity), {1: {"proposals": proposals}}, "test")

    def test_unique_supported_point_preserves_original_direct_rows(self):
        before = copy.deepcopy(self.identity)
        changed, decisions = self.apply([{"xy": [10, 10], "confidence": .8}])
        self.assertTrue(decisions[0]["applied"])
        self.assertEqual(self.identity, before)
        self.assertEqual(changed["track"][::2], before["track"][::2])
        self.assertIsNone(changed["track"][1]["bbox_xyxy"])
        self.assertFalse(changed["track"][1]["is_strong_anchor"])
        self.assertEqual(_point_status(changed["track"][1]["observation_type"]), "DETECTED")
        observations, _ = _direct_post_release_observations(changed, 0)
        self.assertIn(1, [r["frame_index"] for r in observations])

    def test_no_extrapolation_or_long_gap(self):
        self.identity["track"] = [row(0, "AMBIGUOUS"), row(1), row(2, "AMBIGUOUS")]
        self.assertEqual(gap_windows(self.identity), {})
        self.identity["track"] = [row(0), *[row(i, "AMBIGUOUS") for i in range(1, 4)], row(4)]
        self.assertEqual(gap_windows(self.identity), {})

    def test_conflicting_proposals_abstain(self):
        changed, decisions = self.apply([{"xy": [10, 10], "confidence": .8}, {"xy": [11, 10], "confidence": .9}])
        self.assertFalse(decisions[0]["applied"])
        self.assertEqual(changed, self.identity)

    def test_subthreshold_argmax_not_detection(self):
        changed, decisions = self.apply([{"xy": [10, 10], "confidence": .5}])
        self.assertFalse(decisions[0]["applied"])
        self.assertEqual(changed, self.identity)

    def test_tracker_support_alone_not_enough(self):
        self.identity["track"][1]["center_y_px"] = 100.
        _, decisions = self.apply([{"xy": [10, 100], "confidence": .99}])
        self.assertFalse(decisions[0]["applied"])

    def test_no_sequential_propagation(self):
        self.identity["track"] = [row(0), row(1, "AMBIGUOUS"), row(2, "AMBIGUOUS"), row(3)]
        windows = gap_windows(self.identity)
        changed, _ = supplement(self.identity, windows, {1: {"proposals": [{"xy": [10, 12], "confidence": .9}]},
                                                        2: {"proposals": []}}, "test")
        self.assertEqual(windows[2]["brackets"], [0, 3])
        self.assertEqual(changed["track"][2], self.identity["track"][2])


class ContradictionVetoTest(unittest.TestCase):
    release = {"release_epoch": {"lower_frame": 0, "upper_frame": 2}, "trusted_flight": {"frames": []}}
    def identity(self, middle_conf=.1, middle_xy=(10., 50.), strong=False, neighbor_agreement=.9):
        rows = [row(i) for i in range(3)]
        for item in rows:
            item["evidence"] = [{"source": "tapnext_auto_anchor", "agreement": neighbor_agreement,
                                  "direct_motion_agreement": neighbor_agreement}]
            item["raw_confidence"] = .8
            item["is_strong_anchor"] = False
        rows[1].update(center_x_px=middle_xy[0], center_y_px=middle_xy[1], raw_confidence=middle_conf,
                       is_strong_anchor=strong)
        rows[1]["evidence"][0].update(agreement=.2, direct_motion_agreement=.2)
        return {"track": rows}

    def test_triply_contradictory_weak_spike_is_demoted(self):
        identity = self.identity()
        planned = contradiction_plan(identity, self.release)
        self.assertEqual(list(planned), [1])
        changed = demote(identity, planned)
        self.assertEqual(changed["track"][1]["observation_type"], "AMBIGUOUS")
        self.assertEqual(identity["track"][1]["observation_type"], "OBSERVED_SINGLE_EYE")

    def test_strong_or_confident_or_neighbor_unsupported_is_preserved(self):
        self.assertFalse(contradiction_plan(self.identity(strong=True), self.release))
        self.assertFalse(contradiction_plan(self.identity(middle_conf=.15), self.release))
        self.assertFalse(contradiction_plan(self.identity(neighbor_agreement=.1), self.release))

    def test_post_flight_goal_contact_is_out_of_scope(self):
        release = {"release_epoch": {"lower_frame": 10, "upper_frame": 12}, "trusted_flight": {"frames": [13, 14]}}
        self.assertFalse(contradiction_plan(self.identity(), release))


if __name__ == "__main__":
    unittest.main()
