import unittest

from scripts.prepare_weak_observation_gt_pack import representatives
from scripts.score_weak_observation_gt_pack import validate


class WeakObservationGtPackTest(unittest.TestCase):
    def test_one_minimum_per_contiguous_run(self):
        rows = [{"frame_index": f, "raw_confidence": c} for f, c in [(3, .1), (4, .05), (6, .04), (9, .1), (10, .1)]]
        self.assertEqual([r["frame_index"] for r in representatives(rows)], [4, 6, 9])

    def test_verified_visible_requires_box(self):
        draft = [{"annotation_id": "a"}]
        good = [{"annotation_id": "a", "review_status": "VERIFIED", "ball_visible": True,
                 "gt_bbox_xyxy": [1, 2, 3, 4], "gt_center_xy": [2, 3], "gt_apparent_diameter_px": 2}]
        validate(good, draft)
        bad = [{**good[0], "gt_bbox_xyxy": None}]
        with self.assertRaises(ValueError):
            validate(bad, draft)

    def test_temporally_inferred_present_is_ambiguous_only(self):
        draft = [{"annotation_id": "a"}]
        ambiguous = [{"annotation_id": "a", "review_status": "VERIFIED", "ball_visible": None,
                      "gt_bbox_xyxy": None, "gt_center_xy": None,
                      "temporally_inferred_present": True}]
        validate(ambiguous, draft)
        with self.assertRaises(ValueError):
            validate([{**ambiguous[0], "ball_visible": False}], draft)


if __name__ == "__main__":
    unittest.main()
