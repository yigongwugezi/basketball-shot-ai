import unittest

from backend.basketball_eye_fusion import FusionConfig, build_candidate_pool, build_observation_frames, run_temporal_identity_fusion


def payload(model_id, frames):
    return {
        "contract_version": "P-EYE-DETECTOR-OBSERVATION-V1",
        "benchmark_id": "SYNTHETIC",
        "source_video_sha256": "abc123",
        "model": {"id": model_id},
        "frames": frames,
    }


def detection(x, y, confidence, size=10, appearance=None):
    item = {
        "center_x": x,
        "center_y": y,
        "bbox_xyxy": [x - size / 2, y - size / 2, x + size / 2, y + size / 2],
        "confidence": confidence,
    }
    if appearance is not None:
        item["appearance_embedding"] = appearance
    return item


class BasketballEyeFusionTest(unittest.TestCase):
    def test_product_grouping_does_not_join_distinct_balls_through_a_weak_bridge(self):
        inputs = [payload("eye_a", [{"frame_index": 0, "detections": [
            detection(0, 20, 0.9), detection(8, 20, 0.8), detection(4, 20, 0.1),
        ]}])]
        pool = build_candidate_pool(inputs)
        self.assertEqual(len(build_observation_frames(pool)[0]), 1)
        grouped = build_observation_frames(pool, FusionConfig(product_spatial_grouping=True))[0]
        self.assertEqual(len(grouped), 2)
        self.assertEqual(sum(len(item.members) for item in grouped), 3)

    def test_product_duplicate_proposals_do_not_outvote_an_independent_eye(self):
        a = payload("eye_a", [{"frame_index": 0, "detections": [detection(0, 20, 0.8)]}])
        b = payload("eye_b", [{"frame_index": 0, "detections": [detection(2, 20, 0.7)]}])
        duplicate = payload("eye_a", [{"frame_index": 0, "detections": [detection(1, 20, 0.6)] * 8}])
        config = FusionConfig(product_spatial_grouping=True)
        original = build_observation_frames(build_candidate_pool([a, b]), config)[0][0]
        repeated = build_observation_frames(build_candidate_pool([a, b, duplicate]), config)[0][0]
        self.assertEqual(original.center_x, repeated.center_x)
        self.assertEqual(original.detector_score, repeated.detector_score)
        self.assertEqual(len(repeated.members), 10)

    def test_multi_eye_candidates_cluster_and_preserve_provenance(self):
        inputs = [
            payload("eye_a", [{"frame_index": 0, "timestamp": 0.0, "detections": [detection(100, 50, 0.6)]}]),
            payload("eye_b", [{"frame_index": 0, "timestamp": 0.0, "detections": [detection(102, 51, 0.7)]}]),
        ]
        frames = build_observation_frames(build_candidate_pool(inputs))
        self.assertEqual(len(frames[0]), 1)
        obs = frames[0][0]
        self.assertEqual(set(obs.sources), {"eye_a", "eye_b"})
        self.assertEqual(len(obs.members), 2)
        self.assertGreater(obs.detector_score, 0.7)

    def test_temporal_identity_rescues_low_confidence_consistent_path(self):
        frames = []
        for index in range(6):
            true_x = 20 + index * 8
            detections = [detection(true_x, 40, 0.18, size=12, appearance=[1.0, 0.0])]
            if index in (2, 3):
                detections.append(detection(160 - index * 3, 100, 0.92, size=26, appearance=[0.0, 1.0]))
            frames.append({"frame_index": index, "timestamp": index / 30, "detections": detections})
        result = run_temporal_identity_fusion([payload("eye_a", frames)])
        chosen = [x for x in result["track"] if x["observation_type"] != "INTERPOLATED"]
        self.assertEqual([x["center_x_px"] for x in chosen], [20, 28, 36, 44, 52, 60])
        self.assertGreaterEqual(sum(x["observation_type"] == "OBSERVED_LOW_CONF_RESCUED" for x in chosen), 4)

    def test_internal_gap_is_explicit_interpolation(self):
        frames = [
            {"frame_index": 0, "timestamp": 0.0, "detections": [detection(10, 10, 0.7)]},
            {"frame_index": 1, "timestamp": 1 / 30, "detections": [detection(20, 10, 0.7)]},
            {"frame_index": 2, "timestamp": 2 / 30, "detections": []},
            {"frame_index": 3, "timestamp": 3 / 30, "detections": [detection(40, 10, 0.7)]},
        ]
        result = run_temporal_identity_fusion([payload("eye_a", frames)])
        by_frame = {x["frame_index"]: x for x in result["track"]}
        self.assertEqual(by_frame[2]["observation_type"], "INTERPOLATED")
        self.assertAlmostEqual(by_frame[2]["center_x_px"], 30.0)
        self.assertIn("not a detector observation", by_frame[2]["warning"])

    def test_bidirectional_support_is_exposed(self):
        frames = [
            {"frame_index": 0, "timestamp": 0.0, "detections": [detection(10, 20, 0.6)]},
            {"frame_index": 1, "timestamp": 1 / 30, "detections": [detection(18, 20, 0.6)]},
            {"frame_index": 2, "timestamp": 2 / 30, "detections": [detection(26, 20, 0.6)]},
        ]
        result = run_temporal_identity_fusion([payload("eye_a", frames)])
        middle = next(x for x in result["track"] if x["frame_index"] == 1)
        self.assertGreater(middle["forward_support"], 0.0)
        self.assertGreater(middle["backward_support"], 0.0)

    def test_ambiguity_is_not_hidden(self):
        config = FusionConfig(ambiguity_margin=0.5)
        frames = [
            {"frame_index": 0, "timestamp": 0.0, "detections": [detection(10, 20, 0.6), detection(50, 20, 0.59)]},
            {"frame_index": 1, "timestamp": 1 / 30, "detections": [detection(18, 20, 0.6), detection(58, 20, 0.59)]},
        ]
        result = run_temporal_identity_fusion([payload("eye_a", frames)], config)
        self.assertTrue(any(x["observation_type"] == "AMBIGUOUS" for x in result["track"]))

    def test_point_only_sports_ball_eye_is_supported_without_fake_bbox(self):
        point_det = {"center_x": 40, "center_y": 30, "bbox_xyxy": None, "confidence": 0.8}
        inputs = [payload("wasb", [{"frame_index": 0, "timestamp": 0.0, "detections": [point_det]}])]
        result = run_temporal_identity_fusion(inputs)
        self.assertEqual(result["track"][0]["center_x_px"], 40)
        self.assertIsNone(result["track"][0]["bbox_xyxy"])
        self.assertIsNone(result["track"][0]["apparent_short_side_px"])

    def test_flat_edge_clipped_box_is_skipped_without_aborting_fusion(self):
        flat = {
            "center_x": 380,
            "center_y": 480,
            "bbox_xyxy": [326.529, 480.0, 443.722, 480.0],
            "confidence": 0.9,
        }
        good = detection(40, 30, 0.8)
        inputs = [payload("eye_a", [{"frame_index": 0, "timestamp": 0.0, "detections": [flat, good]}])]

        result = run_temporal_identity_fusion(inputs)

        self.assertEqual(len(result["track"]), 1)
        self.assertEqual(result["track"][0]["center_x_px"], 40)

    def test_no_teleport_gate_and_strong_anchor_select_consistent_segment(self):
        eye_a = []
        eye_b = []
        # Weak pre-anchor candidate chains live in other image regions.  They must
        # not be stitched to the later strong basketball anchors by one-frame jumps.
        for index in range(3):
            eye_a.append({"frame_index": index, "timestamp": index / 30, "detections": [detection(20 + 5 * index, 200, 0.15, size=14)]})
            eye_b.append({"frame_index": index, "timestamp": index / 30, "detections": [detection(21 + 5 * index, 201, 0.14, size=14)]})
        for index in range(3, 7):
            eye_a.append({"frame_index": index, "timestamp": index / 30, "detections": [detection(600, 180, 0.08, size=14)]})
            eye_b.append({"frame_index": index, "timestamp": index / 30, "detections": [detection(601, 181, 0.08, size=14)]})
        for index in range(7, 12):
            x = 320 + 10 * (index - 7)
            eye_a.append({"frame_index": index, "timestamp": index / 30, "detections": [detection(x, 90, 0.90, size=24)]})
            eye_b.append({"frame_index": index, "timestamp": index / 30, "detections": [detection(x + 1, 91, 0.88, size=24)]})

        result = run_temporal_identity_fusion([payload("eye_a", eye_a), payload("eye_b", eye_b)])
        self.assertEqual(result["summary"]["track_start_frame"], 7)
        self.assertEqual(result["summary"]["track_end_frame"], 11)
        self.assertEqual(result["summary"]["selected_anchor_frames"], 5)
        self.assertTrue(all(x["center_x_px"] < 400 for x in result["track"] if x.get("center_x_px") is not None))

    def test_path_conditioned_ambiguity_rejects_runner_that_breaks_identity(self):
        frames = [
            {"frame_index": 0, "timestamp": 0.0, "detections": [detection(20, 20, 0.8, size=10)]},
            {"frame_index": 1, "timestamp": 1 / 30, "detections": [
                detection(25, 20, 0.55, size=10),
                detection(110, 20, 0.95, size=10),
            ]},
            {"frame_index": 2, "timestamp": 2 / 30, "detections": [detection(30, 20, 0.8, size=10)]},
        ]
        result = run_temporal_identity_fusion([payload("eye_a", frames)], FusionConfig(ambiguity_margin=0.2))
        middle = next(x for x in result["track"] if x["frame_index"] == 1)
        self.assertAlmostEqual(middle["center_x_px"], 25.0)
        self.assertNotEqual(middle["observation_type"], "AMBIGUOUS")



if __name__ == "__main__":
    unittest.main()
