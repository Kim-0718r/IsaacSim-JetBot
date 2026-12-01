import unittest
from unittest.mock import patch
import numpy as np
from jetbot.sim.navigation import local_gate, CommandLease
from jetbot.experiments.research_cases import static_cases, motion_cases, polygon, robot_polygon, intersects, clearance


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.footprint={"front":.07,"rear":-.09,"width":.134}
        self.pose=(np.zeros(3),0.)

    def test_stale_and_missing_depth_fail_closed(self):
        self.assertEqual(local_gate(None,None,self.pose,self.footprint)["decision"],"UNKNOWN")
        for age in (1.,float("nan"),-.1):
            self.assertEqual(local_gate(np.ones((2,2)),None,self.pose,self.footprint,age_s=age)["decision"],"UNKNOWN")

    def test_lease_requires_both_clocks(self):
        lease=CommandLease();lease.allow(1,10)
        self.assertTrue(lease.active(1.1,10.1))
        self.assertFalse(lease.active(1.21,10.1))
        self.assertFalse(lease.active(1.1,10.76))
        lease.stop();self.assertFalse(lease.active(1,10))

    def test_obstacle_and_missing_floor(self):
        points=np.zeros((10,10,3));points[...,0]=.3;points[...,2]=.1
        with patch("jetbot.sim.navigation.unproject",return_value=(points,np.ones((10,10),bool))):
            self.assertEqual(local_gate(None,{},self.pose,self.footprint)["decision"],"UNKNOWN")
            self.assertEqual(local_gate(np.ones((10,10)),{"fx":200},self.pose,self.footprint)["decision"],"BLOCKED")
            points[...,2]=0
            self.assertEqual(local_gate(np.ones((10,10)),{"fx":200},self.pose,self.footprint)["decision"],"UNKNOWN")

    def test_exact_polygon_scoring_for_rotation(self):
        from jetbot.experiments.research_cases import obj
        lane=robot_polygon(*self.pose,self.footprint,margin=.05,horizon=2.5)
        self.assertTrue(intersects(lane,polygon(obj(1,0,yaw=25))))
        self.assertFalse(intersects(lane,polygon(obj(1,.6,yaw=25))))
        self.assertGreater(clearance(lane,polygon(obj(1,.6))),0)

    def test_frozen_plan_sizes(self):
        self.assertEqual(len(static_cases()),18)
        self.assertEqual(len(motion_cases()),7)

    def test_low_surface_is_unknown_not_free(self):
        points=np.zeros((10,10,3));points[...,0]=.3;points[...,2]=.015
        with patch("jetbot.sim.navigation.unproject",return_value=(points,np.ones((10,10),bool))):
            result=local_gate(np.ones((10,10)),{"fx":200},self.pose,self.footprint)
        self.assertEqual(result["reason"],"ambiguous_low_surface")
        self.assertEqual(result["decision"],"UNKNOWN")


if __name__=="__main__":
    unittest.main()
