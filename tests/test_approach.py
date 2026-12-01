import math
import unittest
import numpy as np
from jetbot.sim.approach import match_target, goal_command, observed_clearance


class ApproachTests(unittest.TestCase):
    def test_turn_direction_and_arrival(self):
        a,l,r,_ = goal_command([0,0],0,[.4,.2])
        self.assertEqual(a,'TURN'); self.assertLess(l,0); self.assertGreater(r,0)
        a,l,r,_ = goal_command([0,0],0,[.4,-.2])
        self.assertEqual(a,'TURN'); self.assertGreater(l,0); self.assertLess(r,0)
        self.assertEqual(goal_command([.4,.2],0,[.4,.2])[:3],('ARRIVED',0.,0.))

    def test_target_identity_does_not_depend_on_left_to_right_id(self):
        c = {'id':'C9','cloud':np.array([[1,.4,.1],[1,.41,.2]])}
        self.assertIs(match_target([c],[1,.4,.15]),c)
        self.assertIsNone(match_target([c],[1,-.4,.15]))
        self.assertIsNone(match_target([c,dict(c,id='C10')],[1,.4,.15]))

    def test_invalid_pose_rejected(self):
        with self.assertRaises(ValueError):
            goal_command([float('nan'),0],0,[1,0])

    def test_turn_does_not_decay_into_small_command_stall(self):
        for sign in (-1,1):
            error=sign*math.radians(8.7)
            action,l,r,_=goal_command([0,0],0,[math.cos(error),math.sin(error)])
            self.assertEqual(action,'TURN')
            self.assertGreaterEqual(abs(l),.8)
            self.assertLessEqual(abs(l),1.2)
            self.assertEqual(l,-r)
        # Keep the original alignment requirement; do not "fix" by widening it.
        self.assertEqual(goal_command([0,0],0,[1,math.tan(.059)])[0],'FORWARD')
        self.assertEqual(goal_command([0,0],0,[1,math.tan(.061)])[0],'TURN')

    def test_turn_clearance_covers_body_radius(self):
        footprint={'front':.08,'rear':-.09,'width':.14}
        c={'cloud':np.array([[.1,0,.1]])}
        self.assertLess(observed_clearance([c],[0,0],footprint),0)
        self.assertIsNone(observed_clearance([],[0,0],footprint))

    def test_ideal_kinematics_converges_both_sides(self):
        # Only controller math: does NOT validate Isaac dynamics, perception, or streaming.
        for goal in ([.410,.185],[.456,-.187]):
            p=np.zeros(2); yaw=0.
            for _ in range(3000):
                action,l,r,d = goal_command(p,yaw,goal)
                if action=='ARRIVED':
                    break
                v=.03*(l+r)/2
                p += .02*v*np.array([math.cos(yaw),math.sin(yaw)])
                yaw += .02*.03*(r-l)/.112
            self.assertEqual(action,'ARRIVED')
            self.assertLessEqual(d,.025)

    def test_recorded_target_selection_is_available_and_validated(self):
        from jetbot.experiments.approach_test import load_selection
        for key in ('box','cylinder'):
            row,anchor=load_selection(key)
            self.assertEqual(row['status'],'SELECTED')
            self.assertTrue(np.isfinite(anchor).all())

    def test_live_depth_matches_recorded_anchor_and_goal(self):
        import json
        from jetbot.experiments.approach_test import CAPTURE,load_selection
        from jetbot.vlm.target import proposals,localize
        meta=json.loads((CAPTURE/'static_geometry.json').read_text(encoding='utf-8'))
        candidates,_=proposals(np.load(CAPTURE/'targets_depth.npy'),meta)
        for key in ('box','cylinder'):
            row,anchor=load_selection(key)
            chosen=match_target(candidates,anchor)
            self.assertIsNotNone(chosen)
            loc=localize(chosen,candidates,meta)
            np.testing.assert_allclose(loc['goal_world_xy_m'],row['localization']['goal_world_xy_m'])


if __name__=='__main__':
    unittest.main()
