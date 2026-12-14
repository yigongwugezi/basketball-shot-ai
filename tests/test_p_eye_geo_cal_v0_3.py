import math
import unittest

import cv2
import numpy as np

from backend.p_eye_geo_cal_v0 import CalConfig, board_object_points
from backend.p_eye_geo_cal_v0_3 import UncertaintyConfig, _q, _sample_dimensions, run_geo_cal_v0_3


class TestGeoCalV03(unittest.TestCase):
    def test_line_center_semantics_reduce_inner_span_by_line_width(self):
        cfg = UncertaintyConfig()
        rng1 = np.random.default_rng(7)
        rng2 = np.random.default_rng(7)
        outer = _sample_dimensions(rng1, cfg, "INNER_OUTSIDE_EDGES")
        center = _sample_dimensions(rng2, cfg, "INNER_LINE_CENTER_INTERSECTIONS")
        self.assertAlmostEqual(outer["inner_width_m"] - center["inner_width_m"], cfg.line_width_m, places=9)
        self.assertAlmostEqual(outer["inner_height_m"] - center["inner_height_m"], cfg.line_width_m, places=9)
        self.assertAlmostEqual(center["inner_bottom_offset_m"] - outer["inner_bottom_offset_m"], cfg.line_width_m / 2.0, places=9)

    def test_quantiles(self):
        q = _q([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertIsNotNone(q)
        self.assertAlmostEqual(q["median"], 3.0)
        self.assertLess(q["p2_5"], q["median"])
        self.assertGreater(q["p97_5"], q["median"])

    def test_end_to_end_uncertainty_audit_runs_on_synthetic_geometry(self):
        bid = "SYNTH_GEO_CAL_V03"
        w, h, fps = 852, 480, 30.0
        f = 720.0
        K = np.asarray([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]], dtype=float)
        rvec = np.asarray([0.08, -0.38, 0.03], dtype=float)
        tvec = np.asarray([0.25, -0.15, 7.2], dtype=float)
        R, _ = cv2.Rodrigues(rvec)

        obj = board_object_points(1.800, 1.050, 0.590, 0.450, 0.150)
        img, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        anchors = {
            "benchmark_id": bid,
            "anchor_source": "SYNTHETIC_TEST",
            "points_px": img[:, 0, :].tolist(),
        }
        manifest = {
            "benchmark_id": bid,
            "width_px": w,
            "height_px": h,
            "fps": fps,
            "source_video": "synthetic.mp4",
            "source_video_sha256": "synthetic",
        }
        release = 20
        x2 = {"benchmark_id": bid, "human_ball_release": {"strict_release": {"frame": release}}}

        p0 = np.asarray([-1.2, 0.5, 1.8], dtype=float)
        v0 = np.asarray([1.0, 6.4, 4.6], dtype=float)
        g = np.asarray([0.0, 0.0, -9.80665], dtype=float)
        d_m = 0.760 / math.pi
        measurements = []
        for fi in range(release, release + 10):
            dt = (fi - release) / fps
            pw = p0 + v0 * dt + 0.5 * g * dt * dt
            pc = R @ pw.reshape(3, 1) + tvec.reshape(3, 1)
            x, y, z = pc.ravel()
            u = f * x / z + w / 2
            vv = f * y / z + h / 2
            dia = f * d_m / z
            measurements.append({
                "frame_index": fi,
                "center": {"status": "AVAILABLE", "x_px": float(u), "y_px": float(vv), "uncertainty_px_1sigma_proxy": 0.7},
                "apparent_geometry": {"diameter_status": "AVAILABLE", "minor_axis_px": float(dia), "minor_axis_uncertainty_px_1sigma_proxy": 0.8},
            })
        geo = {"benchmark_id": bid, "measurements": measurements}
        ucfg = UncertaintyConfig(samples_per_semantic=8, anchor_sigma_px=0.25, random_seed=42)
        out = run_geo_cal_v0_3(anchors, manifest, x2, geo, CalConfig(), ucfg)
        self.assertEqual(out["contract_version"], "P-EYE-GEO-CAL-V0.3")
        self.assertEqual(len(out["semantic_ensembles"]), 2)
        self.assertFalse(out["metric_qualification"]["metric_values_publishable"])
        self.assertGreater(out["semantic_ensembles"][0]["successful_samples"], 0)
        self.assertIsNotNone(out["summary"]["outside_edges_release_speed_ci95"])


if __name__ == "__main__":
    unittest.main()
