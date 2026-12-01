"""Run with the Qwen Python environment: python -m unittest discover -s tests -v."""
import importlib
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ModuleTests(unittest.TestCase):
    def test_entry_points_import_without_starting_sim_or_loading_model(self):
        code = (
            "import sys; import jetbot_control, jetbot_camera, jetbot_scene_compare, jetbot_gap_compare, jetbot_research, jetbot_research_motion, jetbot_drive_test, jetbot_target, "
            "jetbot_qwen, jetbot_qwen_probe, jetbot_standalone, my_application; "
            "assert 'isaacsim' not in sys.modules; assert 'torch' not in sys.modules"
        )
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)

    def test_help_without_isaac(self):
        for entry in ("jetbot_control.py", "jetbot_camera.py", "jetbot_scene_compare.py", "jetbot_gap_compare.py", "jetbot_research.py", "jetbot_research_motion.py", "jetbot_drive_test.py", "jetbot_qwen.py", "jetbot_qwen_probe.py"):
            with self.subTest(entry=entry):
                result = subprocess.run([sys.executable, "-B", str(ROOT / entry), "--help"], cwd=ROOT.parent, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_alternative_model_requires_separate_report(self):
        result = subprocess.run([
            sys.executable, "-B", str(ROOT / "jetbot_qwen_probe.py"), "unused",
            "--model", "Qwen/Qwen2.5-VL-7B-Instruct", "--load-in-4bit",
        ], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("preserve the baseline", result.stderr)

    def test_4bit_cpu_rejected_before_model_loading(self):
        result = subprocess.run([
            sys.executable, "-B", str(ROOT / "jetbot_qwen.py"), "unused.png",
            "--device", "cpu", "--load-in-4bit",
        ], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires --device cuda", result.stderr)

    def test_output_paths(self):
        from jetbot.paths import CAMERA_CAPTURES, COMPARISON_CAPTURES
        self.assertEqual(CAMERA_CAPTURES, ROOT / "camera_captures")
        self.assertEqual(COMPARISON_CAPTURES, ROOT / "comparison_captures")

    def test_unified_policy_fail_closed(self):
        from jetbot.vlm.policy import decision_to_action
        self.assertEqual(decision_to_action("NO")["action"], "FORWARD")
        for raw in ("YES", "UNKNOWN", "", None, "No", "NO.", "NO because it is clear", "FORWARD", {}, []):
            with self.subTest(raw=raw):
                self.assertEqual(decision_to_action(raw)["action"], "STOP")
        self.assertFalse(decision_to_action("NO.")["valid"])
        self.assertTrue(decision_to_action("UNKNOWN")["valid"])

    def test_unified_policy_dimensions(self):
        from jetbot.vlm.policy import CorridorPolicy
        for values in ((0, .05, 2.5), (.13, -.1, 2.5), (.13, .05, 0), (.13, .05, float("nan"))):
            with self.assertRaises(ValueError):
                CorridorPolicy(*values)
        policy = CorridorPolicy(.13, .05, 2.5)
        self.assertIn("2.50000", policy.question())
        self.assertIn("0.23000", policy.question())

    def test_unified_ground_truth_finite_range(self):
        from jetbot.vlm.policy import CorridorPolicy, expected_blocked
        geometry = {"robot_bounds_world_m": {"min": [-.1, -.1, 0], "max": [.1, .1, .2]},
                    "box_yaw_deg": 0, "box_size_m": .2}
        policy = CorridorPolicy(.2, .05, 1.0)
        cases = ((None, "NO"), ([.5, 0, .1], "YES"), ([.5, .5, .1], "NO"),
                 ([2, 0, .1], "NO"), ([-.5, 0, .1], "NO"), ([1.15, 0, .1], "YES"))
        for center, expected in cases:
            with self.subTest(center=center):
                self.assertEqual(expected_blocked({"box_center": center}, geometry, policy), expected)

    def test_unified_describe_conflict(self):
        result = subprocess.run([
            sys.executable, "-B", str(ROOT / "jetbot_qwen.py"), "unused.png", "--unified", "--describe",
        ], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot be combined", result.stderr)

    def test_unified_evaluation_errors_stop_and_truth_does_not_choose_action(self):
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from jetbot.vlm.probe import run_unified
        geometry = {"robot_width_m": .2, "safety_margin_per_side_m": .05,
                    "robot_bounds_world_m": {"min": [-.1, -.1, 0], "max": [.1, .1, .2]},
                    "box_yaw_deg": 0, "box_size_m": .2}
        scenes = [{"image": "error.png", "box_center": None},
                  {"image": "blocked.png", "box_center": [.5, 0, .1]},
                  {"image": "clear.png", "box_center": None}]
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(folder=Path(directory), report=Path(directory) / "report.json",
                                   model="test", load_in_4bit=False, lookahead_m=2.5)
            with patch("jetbot.vlm.probe.load_model", return_value=(object(), object())), \
                 patch("jetbot.vlm.probe.build_prompt", side_effect=lambda processor, q: q), \
                 patch("jetbot.vlm.probe.classify_image", side_effect=[RuntimeError("test failure"), "NO", "YES"]) as infer, \
                 patch("builtins.print"):
                self.assertEqual(run_unified(args, scenes, geometry), 1)
            report = json.loads(args.report.read_text())
            self.assertEqual([r["action"] for r in report["results"]], ["STOP", "FORWARD", "STOP"])
            self.assertEqual(report["summary"]["invalid_or_error"], 1)
            self.assertEqual(report["summary"]["forward_with_obstacle"], 1)
            self.assertEqual(report["summary"]["policy_violations"], 0)
            # Every image gets the same question; labels are only used after inference.
            self.assertEqual(len({call.args[2] for call in infer.call_args_list}), 1)

    def test_ten_geometry_cases(self):
        from jetbot.experiments.layouts import position_distance_cases, box_half_extent, SAFETY_MARGIN, SIDE_GAP
        cases = position_distance_cases([-0.1, -0.12, 0], [0.1, 0.12, 0.2], [0.04, 0, 0.1])
        self.assertEqual(len(cases), 10)
        self.assertEqual(len({c["name"] for c in cases}), 10)
        self.assertEqual(sum(c["expected_blocked"] == "YES" for c in cases), 3)
        for case in cases[1:]:
            self.assertAlmostEqual(case["box_center"][0] - 0.04, case["camera_forward_ground_distance_m"])
            if case["expected_position"] in ("LEFT", "RIGHT"):
                self.assertEqual(case["expected_blocked"], "NO")
                self.assertAlmostEqual(abs(case["box_center"][1]) - box_half_extent() - 0.12 - SAFETY_MARGIN, SIDE_GAP)

    def test_position_suite_questions(self):
        from jetbot.vlm.probe import scene_questions
        scene = {"expected": {"position": "LEFT", "straight_blocked": "NO"}, "expected_actions": ["FORWARD"]}
        specs = scene_questions(scene, True)
        self.assertEqual([s[0] for s in specs], ["position", "straight_blocked", "action"])
        self.assertEqual([s[3] for s in specs], [["LEFT"], ["NO"], ["FORWARD"]])

    def test_corridor_overlap_boundary(self):
        from jetbot.experiments.layouts import blocks_corridor, box_half_extent, SAFETY_MARGIN
        boundary = 0.12 + SAFETY_MARGIN + box_half_extent()
        self.assertTrue(blocks_corridor(1.0, boundary - 1e-4, [-0.1, -0.12, 0], [0.1, 0.12, 0.2]))
        self.assertFalse(blocks_corridor(1.0, boundary + 1e-4, [-0.1, -0.12, 0], [0.1, 0.12, 0.2]))

    def test_prompt_contract(self):
        from jetbot.vlm.prompts import ACTIONS, QUESTIONS
        self.assertEqual(ACTIONS, {"FORWARD", "LEFT", "RIGHT", "STOP"})
        self.assertEqual(set(QUESTIONS), {"center_object", "straight_blocked"})

    def test_drive_commands(self):
        import numpy as np
        from jetbot.sim.drive import JetbotDrive
        class Robot:
            def get_dof_indices(self, names):
                return [0, 1]
            def set_dof_velocity_targets(self, velocities, dof_indices):
                self.targets = velocities.copy()
        robot = Robot()
        drive = JetbotDrive(robot)
        for method, expected in (("forward", [3, 3]), ("backward", [-3, -3]), ("turn_left", [-3, 3]), ("turn_right", [3, -3])):
            getattr(drive, method)(3)
            drive.apply_targets(0, None)
            np.testing.assert_array_equal(robot.targets, [expected])
        drive.stop()
        drive.apply_targets(0, None)
        np.testing.assert_array_equal(robot.targets, [[0, 0]])
        with self.assertRaises(ValueError):
            drive.set_wheel_velocities(float("nan"), 0)


if __name__ == "__main__":
    unittest.main()
