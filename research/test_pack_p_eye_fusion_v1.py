import json
import tempfile
import unittest
from pathlib import Path

from research.pack_p_eye_fusion_v1 import pack


class PackFusionInputTest(unittest.TestCase):
    def test_missing_pose_and_ball_remain_masked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            person = {"bbox": [0, 0, 20, 40], "keypoints": [[10, 20]] * 17,
                      "confidence": [0.9] * 17}
            payloads = [
                {"source_video_sha256": "same", "diagnostics": [
                    {"frame_index": 0, "candidates": [{"observation_id": "f0:c0", "center_x_px": 10,
                        "center_y_px": 20, "short_side_px": 5, "raw_confidence": 0.8,
                        "sources": ["current_general_ball"]}]},
                    {"frame_index": 1, "candidates": []}]},
                {"source_video_sha256": "same", "frames": [
                    {"frame_index": 0, "pose": person}, {"frame_index": 1, "pose": None}]},
                {"source_video_sha256": "same", "width_px": 100, "height_px": 100, "frame_count": 2},
            ]
            paths = [root / name for name in ("x1.json", "pose.json", "manifest.json")]
            for path, payload in zip(paths, payloads):
                path.write_text(json.dumps(payload), encoding="utf-8")
            tensors, metadata = pack(*paths)
            self.assertEqual(metadata["candidate_rows"], 1)
            self.assertEqual(metadata["pose_frames"], 1)
            self.assertEqual(tensors["person_mask"].tolist(), [[[True], [False]]])
            self.assertEqual(tensors["ball_mask"].tolist(), [[[True], [False]]])


if __name__ == "__main__":
    unittest.main()
