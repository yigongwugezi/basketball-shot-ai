from __future__ import annotations

import unittest
import numpy as np
import cv2

from backend.p_eye_geo_v0 import GeoConfig, _radial_edge_estimator, _adaptive_color_ellipse


class TestPEyeGeoV0(unittest.TestCase):
    def test_radial_circle_recovers_center_and_diameter(self):
        image = np.full((160, 220, 3), (180, 170, 120), dtype=np.uint8)
        center = (111, 78)
        radius = 13
        cv2.circle(image, center, radius, (50, 90, 180), -1, lineType=cv2.LINE_AA)
        out = _radial_edge_estimator(image, center[0] + 0.8, center[1] - 0.6, 2 * radius, GeoConfig())
        self.assertEqual(out['status'], 'AVAILABLE')
        self.assertLess(abs(out['center_x_px'] - center[0]), 1.5)
        self.assertLess(abs(out['center_y_px'] - center[1]), 1.5)
        self.assertLess(abs(out['diameter_px'] - 2 * radius), 3.0)

    def test_color_ellipse_recovers_minor_axis(self):
        image = np.full((160, 220, 3), (190, 180, 130), dtype=np.uint8)
        center = (105, 83)
        cv2.ellipse(image, center, (15, 11), 18, 0, 360, (45, 80, 175), -1, lineType=cv2.LINE_AA)
        out = _adaptive_color_ellipse(image, center[0], center[1], 24.0, GeoConfig())
        self.assertEqual(out['status'], 'AVAILABLE')
        self.assertLess(abs(out['center_x_px'] - center[0]), 2.0)
        self.assertLess(abs(out['center_y_px'] - center[1]), 2.0)
        self.assertGreater(out['minor_axis_px'], 16.0)
        self.assertLess(out['minor_axis_px'], 28.0)


if __name__ == '__main__':
    unittest.main()
