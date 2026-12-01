import unittest
from jetbot.sim.navigation import straight_wheel_targets
from jetbot.experiments.drive_test import cases


class DrivingDemoTests(unittest.TestCase):
    def test_left_drift_corrects_right(self):
        left,right,status=straight_wheel_targets([0,.01,0],.02,[0,0,0],0)
        self.assertTrue(status["valid"])
        self.assertGreater(left,right)
        self.assertGreaterEqual(right,1.75)

    def test_right_drift_corrects_left(self):
        left,right,status=straight_wheel_targets([0,-.01,0],-.02,[0,0,0],0)
        self.assertTrue(status["valid"])
        self.assertGreater(right,left)

    def test_large_deviation_stops(self):
        for pose,yaw in (([0,.05,0],0),([0,0,0],.3)):
            left,right,status=straight_wheel_targets(pose,yaw,[0,0,0],0)
            self.assertFalse(status["valid"])
            self.assertEqual((left,right),(0,0))

    def test_straight_track_and_finite_suite(self):
        left,right,status=straight_wheel_targets([.3,0,0],0,[0,0,0],0)
        self.assertEqual((left,right),(2.5,2.5))
        self.assertEqual(len(cases()),4)
        self.assertEqual([c["expected"] for c in cases()],["GOAL_REACHED","GOAL_REACHED","OBSTACLE_STOP","OBSTACLE_STOP"])


if __name__=="__main__":
    unittest.main()
