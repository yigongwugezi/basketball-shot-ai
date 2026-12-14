import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_p_eye_benchmark.py"
spec = importlib.util.spec_from_file_location("validate_p_eye_benchmark", SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


class BenchmarkValidationTest(unittest.TestCase):
    def make_benchmark(self, root: Path) -> Path:
        source = root / "source.avi"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (16, 12))
        self.assertTrue(writer.isOpened())
        frames = [np.full((12, 16, 3), value, dtype=np.uint8) for value in (10, 20)]
        for frame in frames:
            writer.write(frame)
        writer.release()
        benchmark = root / "case"
        frames_dir = benchmark / "frames"
        frames_dir.mkdir(parents=True)
        for index, frame in enumerate(frames):
            self.assertTrue(cv2.imwrite(str(frames_dir / f"frame_{index:06d}.jpg"), frame))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        (benchmark / "canonical_manifest.json").write_text(json.dumps({
            "benchmark_id": "TEST", "frame_count": 2, "fps": 30.0,
            "width_px": 16, "height_px": 12, "source_video": str(source),
            "source_video_sha256": digest, "source_path": str(source), "case_video": str(source),
        }), encoding="utf-8")
        return benchmark

    def test_valid_inventory_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = module.validate_benchmark(self.make_benchmark(Path(temporary)))
        self.assertTrue(result["valid"])
        self.assertEqual(result["frame_count"], 2)

    def test_missing_frame_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            benchmark = self.make_benchmark(Path(temporary))
            manifest_path = benchmark / "canonical_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["frame_count"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                module.validate_benchmark(benchmark)

    def test_decoded_inventory_wins_over_wrong_container_frame_count(self):
        class Capture:
            reads = 0

            def get(self, key):
                return {
                    cv2.CAP_PROP_FRAME_WIDTH: 16,
                    cv2.CAP_PROP_FRAME_HEIGHT: 12,
                    cv2.CAP_PROP_FPS: 30,
                    cv2.CAP_PROP_FRAME_COUNT: 9,
                }[key]

            def read(self):
                self.reads += 1
                return (self.reads <= 2, object())

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as temporary:
            benchmark = self.make_benchmark(Path(temporary))
            with patch.object(module.cv2, "VideoCapture", side_effect=[Capture(), Capture()]):
                result = module.validate_benchmark(benchmark)
        self.assertTrue(result["valid"])


if __name__ == "__main__":
    unittest.main()
