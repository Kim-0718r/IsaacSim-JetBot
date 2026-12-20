import unittest
from unittest.mock import patch
import numpy as np
from jetbot.sim.navigation import local_gate, CommandLease, FrameGuard
from jetbot.experiments.research_cases import polygon, robot_polygon, intersects, clearance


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

    def test_used_frame_stays_rejected_after_stopping(self):
        frame=np.array([[1.,np.inf],[np.nan,2.]])
        guard=FrameGuard()
        self.assertTrue(guard.accept(frame))
        self.assertTrue(guard.accept(frame.copy()))  # never moved: static view is valid
        guard.mark_motion()
        self.assertFalse(guard.accept(frame.copy()))
        self.assertFalse(guard.accept(frame.copy()))  # the next, stopped cycle too
        self.assertTrue(guard.accept(frame+.001))
        self.assertTrue(guard.accept(frame+.001))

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

    def test_low_surface_is_unknown_not_free(self):
        points=np.zeros((10,10,3));points[...,0]=.3;points[...,2]=.015
        with patch("jetbot.sim.navigation.unproject",return_value=(points,np.ones((10,10),bool))):
            result=local_gate(np.ones((10,10)),{"fx":200},self.pose,self.footprint)
        self.assertEqual(result["reason"],"ambiguous_low_surface")
        self.assertEqual(result["decision"],"UNKNOWN")


if __name__=="__main__":
    unittest.main()


class TurnMemoryTests(unittest.TestCase):
    """The turn circle is judged from every depth pixel, including ones seen earlier."""

    def setUp(self):
        import json
        from jetbot.experiments.approach_test import CAPTURE
        from jetbot.experiments.depth import unproject
        meta = json.loads((CAPTURE/'static_geometry.json').read_text(encoding='utf-8'))
        self.calibration, self.footprint = meta['calibration'], meta['footprint']
        matrix = np.asarray(self.calibration['camera_to_world_row'])
        rays, _ = unproject(np.ones((360, 640)), self.calibration)
        origin = matrix[3, :3]
        down = rays[..., 2]-origin[2]
        floor = np.where(down < -1e-9, -origin[2]/np.where(down < -1e-9, down, -1.), np.inf)
        self.floor = np.where(floor < .10, np.inf, floor).astype(np.float32)  # Camera near limit.
        self.points = origin+(rays-origin)*np.where(np.isfinite(floor), floor, 0.)[..., None]
        self.pose = (np.array([0., 0., 0.]), 0.)
        self.spot = (.45, 0.)  # A circle the first frame sees completely.

    def memory(self, depth):
        from jetbot.sim.navigation import TurnMemory
        memory = TurnMemory()
        memory.add(depth, self.calibration, self.pose, self.footprint)
        return memory

    def with_block(self, xy, pixels=12):
        """A few pixels raised 4 cm above the floor around xy: too few to be an object candidate."""
        depth = self.floor.copy()
        matrix = np.asarray(self.calibration['camera_to_world_row'])
        height, below = matrix[3, 2], matrix[3, :2]
        # The floor point behind xy on the same ray: scaling its depth lifts it to 4 cm above xy.
        behind = below+(np.asarray(xy)-below)*height/(height-.04)
        distance = np.linalg.norm(self.points[..., :2]-behind, axis=2)
        rows, cols = np.unravel_index(np.argsort(distance, axis=None)[:pixels], distance.shape)
        depth[rows, cols] *= (height-.04)/height
        return depth

    def test_seen_floor_is_clear_and_the_unseen_share_is_reported(self):
        report = self.memory(self.floor).check(self.spot, 0., self.footprint)
        self.assertEqual(report['status'], 'CLEAR', report)
        self.assertLess(report['unobserved_share'], .05)

    def test_blind_band_below_the_near_limit_is_unobserved_not_missing_floor(self):
        report = self.memory(self.floor).check((.2, 0.), 0., self.footprint)
        self.assertGreater(report['floor_coverage'], .95, report)
        self.assertGreater(report['unobserved_share'], .1, report)

    def test_small_obstacle_blocks_and_stays_remembered(self):
        memory = self.memory(self.with_block((.45, .12)))
        self.assertEqual(memory.check(self.spot, 0., self.footprint)['status'], 'BLOCKED')
        memory.add(self.floor, self.calibration, self.pose, self.footprint)
        self.assertEqual(memory.check(self.spot, 0., self.footprint)['status'], 'BLOCKED')

    def test_circle_outside_every_view_or_without_depth_is_unknown(self):
        self.assertEqual(self.memory(self.floor).check((-1., 0.), 0., self.footprint)['reason'],
                         'turn_circle_not_in_view')
        blind = np.full((360, 640), np.inf, dtype=np.float32)
        self.assertEqual(self.memory(blind).check(self.spot, 0., self.footprint)['status'], 'UNKNOWN')
