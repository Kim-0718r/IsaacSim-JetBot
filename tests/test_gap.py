import unittest
from unittest.mock import patch
import numpy as np
from jetbot.experiments.layouts import gap_cases
from jetbot.experiments.depth import gap_decision, connected_regions, measure_gap


class GapTests(unittest.TestCase):
    def test_width_is_not_enough_when_offset(self):
        self.assertEqual(gap_decision(.17, -.17, .2334)[0], "CLEAR")
        self.assertEqual(gap_decision(.29, -.05, .2334)[0], "BLOCKED")
        self.assertEqual(gap_decision(.1167, -.1167, .2334)[0], "UNKNOWN")
        self.assertEqual(gap_decision(.09, -.09, .2334)[0], "BLOCKED")

    def test_new_suite_includes_distances_and_shifted_controls(self):
        cases = gap_cases([-.1, -.0667, 0], [.1, .0667, .25], [.07, 0, .09])
        self.assertEqual(len(cases), 24)
        self.assertEqual(sum(c["expected_gap_decision"] == "CLEAR" for c in cases), 6)
        self.assertEqual(sum(c["expected_gap_decision"] == "UNKNOWN" for c in cases), 3)
        self.assertEqual(sum(c["expected_gap_decision"] == "BLOCKED" for c in cases), 15)

    def test_separate_depth_components_not_one_combined_bbox(self):
        points = np.zeros((10, 15, 3))
        points[..., 0] = 1
        points[:, :5, 1] = .17
        points[:, :5, 2] = .15
        points[:, 10:, 1] = -.17
        points[:, 10:, 2] = .15
        bounds = {"min": [-.1, -.0667, 0], "max": [.1, .0667, .25]}
        with patch("jetbot.experiments.depth.unproject", return_value=(points, np.ones((10, 15), bool))):
            measured = measure_gap(None, None, bounds)
        self.assertEqual(measured["component_count"], 2)
        self.assertEqual(measured["decision"], "CLEAR")
        self.assertAlmostEqual(measured["gap_width_m"], .34)

    def test_missing_or_merged_surfaces_not_clear(self):
        points = np.zeros((10, 10, 3))
        points[..., 0], points[..., 2] = 1, .15
        bounds = {"min": [-.1, -.0667, 0], "max": [.1, .0667, .25]}
        with patch("jetbot.experiments.depth.unproject", return_value=(points, np.ones((10, 10), bool))):
            self.assertEqual(measure_gap(None, None, bounds)["decision"], "UNKNOWN")
        self.assertEqual(connected_regions(np.zeros((10, 10), bool)), [])


if __name__ == "__main__":
    unittest.main()
