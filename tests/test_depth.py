"""Metric unprojection and no-label-leakage checks, CPU only."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from jetbot.experiments.depth import unproject, measure
from jetbot.vlm.probe import depth_context, validated_depth_inputs


class DepthTests(unittest.TestCase):
    def calibration(self, h=1, w=1):
        return {"height": h, "width": w, "depth_type": "distance_to_image_plane", "units": "meters",
                "fx": 2, "fy": 2, "cx": w/2, "cy": h/2,
                "camera_to_world_row": np.eye(4).tolist()}

    def test_optical_depth_pixel_centers_and_transform(self):
        c = self.calibration(1, 3)
        c["camera_to_world_row"][3][:3] = [1, 2, 3]
        points, valid = unproject(np.array([[2., 2., 2.]]), c)
        np.testing.assert_allclose(points, [[[0, 2, 1], [1, 2, 1], [2, 2, 1]]])
        self.assertTrue(valid.all())

    def test_invalid_depth_does_not_clear_path(self):
        c = self.calibration(1, 4)
        r = measure(np.array([[np.nan, np.inf, 0, -1]]), c, {"min": [-.1, -.1, 0], "max": [.1, .1, .2]})
        self.assertEqual(r["blocked_observed"], "UNKNOWN")
        self.assertIsNone(r["visible_obstacle"])

    def test_calibration_shape_and_units_rejected(self):
        c = self.calibration()
        with self.assertRaises(ValueError):
            unproject(np.ones((2, 2)), c)
        c["units"] = "centimeters"
        with self.assertRaises(ValueError):
            unproject(np.ones((1, 1)), c)

    def test_floor_removed_and_obstacle_detected(self):
        c = self.calibration(10, 10)
        # Synthetic known world points isolate floor removal and corridor test.
        points = np.zeros((10, 10, 3))
        points[..., 0] = 1
        bounds = {"min": [-.1, -.1, 0], "max": [.1, .1, .2]}
        with patch("jetbot.experiments.depth.unproject", return_value=(points, np.ones((10, 10), bool))):
            self.assertEqual(measure(np.ones((10, 10)), c, bounds)["blocked_observed"], "NO")
            points[:2, :, 2] = .1
            self.assertEqual(measure(np.ones((10, 10)), c, bounds)["blocked_observed"], "YES")

    def test_prompt_whitelist_excludes_ground_truth_and_depth_decision(self):
        measured = {"corridor_x_from_front_m": [0, 2.5], "corridor_lateral_m": [-.1, .1],
                    "observed_floor_forward_range_m": [.07, 2.45], "visible_obstacle": None,
                    "expected": "SECRET_LABEL", "blocked_observed": "SECRET_DECISION"}
        prompt = depth_context(measured)
        self.assertNotIn("SECRET", prompt)
        self.assertIn("Unobserved space is not certified free", prompt)

    def test_failed_depth_gate_prevents_vlm_inputs(self):
        with patch("jetbot.experiments.depth.evaluate", return_value={"corridor_passed": False}):
            with self.assertRaises(ValueError):
                validated_depth_inputs(None, 2.5)
        with patch("jetbot.experiments.depth.evaluate", return_value={"corridor_passed": True, "lookahead_m": 2.5}):
            with self.assertRaises(ValueError):
                validated_depth_inputs(None, 3.)


if __name__ == "__main__":
    unittest.main()
