"""Small regression checks for WASB image-space evaluation."""
import unittest

import torch  # Before downstream sklearn imports on Windows.
import numpy as np

from scripts.finetune_wasb_phone_domain_v0 import DATA, metrics, preprocess_fit, Triplets
from scripts.audit_wasb_burned_signal import measure
from scripts.report_wasb_domain_trial import counts


class WasbProtocolTest(unittest.TestCase):
    def test_portrait_geometry_roundtrip(self):
        for height, width in ((640, 360), (853, 479), (480, 852)):
            _, scale, left, top = preprocess_fit(np.zeros((height, width, 3), np.uint8))
            corners = np.array([[0, 0], [width - 1, height - 1]], dtype=float)
            projected = corners * scale + [left, top]
            self.assertTrue(np.all(projected >= 0))
            self.assertTrue(np.all(projected < [512, 288]))
            np.testing.assert_allclose((projected - [left, top]) / scale, corners)

    def test_unique_center_original_pixels_and_explicit_visibility(self):
        class Model(torch.nn.Module):
            def forward(self, images):
                output = torch.full((len(images), 3, 32, 32), -10.0)
                output[:, :, 8, 16] = 10
                return [output]

        labels = {"xy": torch.tensor([[[8., 8.]] * 3, [[-1., -1.]] * 3]),
                  "visible": torch.tensor([[True] * 3, [True] * 3]),
                  "scale": torch.full((2, 3, 2), .25)}
        result = metrics(Model(), [(torch.zeros(2, 9, 32, 32), None, labels)])
        self.assertEqual(result["frame_evaluations"], 2)  # Not 6.
        self.assertEqual(result["visible"], 2)  # Coordinates do not set visibility.
        self.assertEqual(result["tp"], 0)  # 8 heatmap pixels = 32 image pixels.
        self.assertEqual(result["fn"], 2)

    def test_validation_centers_unique(self):
        dataset = Triplets("val")
        if not dataset.rows and not DATA.exists():
            self.skipTest("WASB validation dataset is not available")
        centers = [str(row[1]) for row in dataset.rows]
        self.assertEqual(len(centers), len(set(centers)))
        self.assertEqual(len(centers), 58)

    def test_argmax_is_not_a_qualified_proposal(self):
        heatmap = np.zeros((288, 512), np.float32)
        heatmap[10, 10] = .5
        result = measure(heatmap, np.array([[1., 0, 0], [0, 1., 0]]), (288, 512),
                         {"visible": True, "xy": [10, 10]})
        self.assertEqual(result["distance_px"], 0)
        self.assertEqual(result["proposal_count"], 0)
        result["frame"] = 0
        totals = counts([result])
        self.assertEqual(totals["argmax_hits"], 1)
        self.assertEqual(totals["hits"], 0)

    def test_padding_peak_is_not_a_proposal(self):
        heatmap = np.zeros((288, 512), np.float32)
        heatmap[10, 10] = .9
        # Fit padding begins at x=100, so x=10 maps outside the image.
        result = measure(heatmap, np.array([[1., 0, 100], [0, 1., 0]]), (288, 100))
        self.assertEqual(result["proposal_count"], 0)


if __name__ == "__main__":
    unittest.main()
