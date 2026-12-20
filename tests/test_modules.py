"""Run with a Python environment containing NumPy: python -m unittest discover -s tests -v."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ModuleTests(unittest.TestCase):
    def test_entry_points_import_without_starting_sim_or_loading_model(self):
        code = (
            "import sys; import jetbot_approach, jetbot_approach_test; "
            "assert 'isaacsim' not in sys.modules; assert 'torch' not in sys.modules"
        )
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)

    def test_output_paths(self):
        from jetbot.paths import COMPARISON_CAPTURES
        self.assertEqual(COMPARISON_CAPTURES, ROOT / "comparison_captures")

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
