import importlib.util
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "augment_p_eye_appearance_v0.py"
spec = importlib.util.spec_from_file_location("appearance_v0", SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


class AppearanceDescriptorV0Test(unittest.TestCase):
    def test_histogram_matches_numpy_at_bin_boundaries(self):
        values = np.arange(256, dtype=np.uint8).reshape(16, 16)
        expected, _ = np.histogram(values, bins=4, range=(0.0, 256.0))
        expected = [round(float(value / expected.sum()), 8) for value in expected]
        self.assertEqual(module._normalized_hist(values, 4, 256.0), expected)

    def test_descriptor_is_normalized_and_fixed_length(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        frame[10:30, 10:30] = (0, 140, 255)
        descriptor = module.appearance_descriptor(frame, [10, 10, 30, 30])
        self.assertIsNotNone(descriptor)
        self.assertEqual(len(descriptor), 20)
        self.assertAlmostEqual(sum(descriptor[:12]), 1.0, places=6)
        self.assertAlmostEqual(sum(descriptor[12:16]), 1.0, places=6)
        self.assertAlmostEqual(sum(descriptor[16:20]), 1.0, places=6)

    def test_invalid_bbox_returns_none(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        self.assertIsNone(module.appearance_descriptor(frame, [5, 5, 5, 10]))


if __name__ == "__main__":
    unittest.main()
