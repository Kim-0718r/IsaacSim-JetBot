import math
import unittest
import numpy as np
from jetbot.sim.approach import match_target, goal_command, observed_clearance, turn_threshold


class ApproachTests(unittest.TestCase):
    def test_turn_direction_and_arrival(self):
        a,l,r,_ = goal_command([0,0],0,[.4,.2])
        self.assertEqual(a,'TURN'); self.assertLess(l,0); self.assertGreater(r,0)
        a,l,r,_ = goal_command([0,0],0,[.4,-.2])
        self.assertEqual(a,'TURN'); self.assertGreater(l,0); self.assertLess(r,0)
        self.assertEqual(goal_command([.4,.2],0,[.4,.2])[:3],('ARRIVED',0.,0.))

    def test_forward_slows_near_goal_within_wheel_limit(self):
        speeds=[]
        for distance in (.5,.175,.12,.07,.03):
            action,l,r,_=goal_command([0,0],0,[distance,0])
            self.assertEqual(action,'FORWARD'); self.assertEqual(l,r)
            speeds.append(l)
        self.assertAlmostEqual(speeds[0],10.)
        self.assertEqual(speeds,sorted(speeds,reverse=True))
        self.assertLess(speeds[-1],4.)
        self.assertGreaterEqual(speeds[-1],3.)
        for distance in (.03,.1,.5):
            for error in (-.059,.059):
                _,l,r,_=goal_command([0,0],0,[distance*np.cos(error),distance*np.sin(error)])
                self.assertLessEqual(max(l,r),10.+1e-9)
                self.assertGreater(min(l,r),0)

    def test_near_goal_heading_error_keeps_rolling(self):
        def action(distance,error):
            return goal_command([0,0],0,[distance*np.cos(error),distance*np.sin(error)])[0]
        self.assertEqual(action(.049,.08),'FORWARD')  # cylinder stop/start case
        self.assertEqual(action(.45,.08),'TURN')      # initial alignment unchanged
        self.assertEqual(action(.049,.5),'TURN')      # a real miss still turns
        for distance in (.03,.05,.1,.2):
            limit=turn_threshold(distance)
            self.assertLessEqual(distance*np.sin(limit),.025)

    def test_only_unchanged_motion_is_carried(self):
        from jetbot.experiments.approach_test import motion_key
        self.assertEqual(motion_key('TURN',.9),motion_key('TURN',1.2))
        self.assertNotEqual(motion_key('TURN',.9),motion_key('TURN',-.9))
        self.assertNotEqual(motion_key('TURN',.9),motion_key('FORWARD',9.))

    def test_stop_scenario_measures_stop_and_restart(self):
        from jetbot.experiments.approach_test import FaultScenario
        def run(name, commands):
            fault=FaultScenario(name)
            action='TURN' if name=='stop_turn' else 'FORWARD'
            self.assertFalse(fault.ready(action))
            fault.pulses[action]=2
            self.assertTrue(fault.ready(action))
            fault.fire(1.,[0,0,0])
            self.assertFalse(fault.ready(action))
            for i,(command,actual) in enumerate(commands):
                fault.record(1.1+i*.1,[command]*2,[actual]*2,[.01*(i+1),0])
            return fault
        fault=run('stop_forward',[(0,8),(0,.05),(0,0)])
        report=fault.summary()
        self.assertAlmostEqual(report['command_zero_after_sim_s'],.1)
        self.assertAlmostEqual(report['wheels_stopped_after_sim_s'],.2)
        self.assertAlmostEqual(report['distance_until_wheels_stopped_m'],.02)
        self.assertTrue(fault.passed('USER_STOP',True,0))
        self.assertFalse(fault.passed('GOAL_REACHED',True,0))
        self.assertFalse(run('stop_turn',[(0,0),(1,1)]).passed('USER_STOP',True,0))
        self.assertTrue(run('lease_expiry',[(0,0),(9,9)]).passed('GOAL_REACHED',True,0))
        self.assertFalse(run('blocked',[(9,9)]).passed('BLOCKED_STOP',True,0))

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


class ClickSelectionTests(unittest.TestCase):
    """select_click on the recorded depth frame: box at (1, .4), cylinder at (1, -.4)."""
    @classmethod
    def setUpClass(cls):
        import json
        from jetbot.experiments.approach_test import CAPTURE
        cls.meta=json.loads((CAPTURE/'static_geometry.json').read_text(encoding='utf-8'))
        cls.depth=np.load(CAPTURE/'targets_depth.npy')
        manifest=json.loads((CAPTURE/'static_manifest.json').read_text(encoding='utf-8'))
        cls.items=next(c['objects'] for c in manifest if c['name']=='targets')

    def pick(self, case):
        from jetbot.experiments.approach_test import auto_pixel
        from jetbot.vlm.target import select_click
        pixel=auto_pixel(case,self.items,self.depth,self.meta)
        self.assertIsNotNone(pixel,case)
        return select_click(self.depth,self.meta,pixel)

    def test_project_is_inverse_of_unproject(self):
        from jetbot.experiments.depth import unproject, project
        calibration=self.meta['calibration']
        points,valid=unproject(self.depth,calibration)
        for u,v in ((10,300),(320,250),(600,200)):
            self.assertTrue(valid[v,u])
            self.assertEqual(project(points[v,u],calibration)[:2],(u,v))

    def test_object_click_matches_recorded_goal(self):
        from jetbot.experiments.approach_test import load_selection
        for case in ('object_box','object_cylinder'):
            result=self.pick(case)
            self.assertEqual((result['status'],result['kind']),('ACCEPTED','object'),result['reason'])
            row,_=load_selection(case.split('_')[1])
            np.testing.assert_allclose(result['goal_world_xy_m'],row['localization']['goal_world_xy_m'])

    def test_floor_click_is_the_clicked_world_point(self):
        result=self.pick('floor')
        self.assertEqual((result['status'],result['kind']),('ACCEPTED','floor'),result['reason'])
        self.assertIsNone(result['anchor_world_xyz_m'])
        self.assertAlmostEqual(result['goal_world_xy_m'][0],.65,delta=.02)
        self.assertAlmostEqual(result['goal_world_xy_m'][1],0.,delta=.02)

    def flat_floor(self):
        from jetbot.experiments.depth import unproject
        points,_=unproject(np.ones(self.depth.shape),self.meta['calibration'])
        origin=np.asarray(self.meta['calibration']['camera_to_world_row'])[3,:3]
        fall=points[...,2]-origin[2]  # height change per metre of image-plane depth
        return np.where(fall<-1e-9,-origin[2]/np.minimum(fall,-1e-9),np.inf).astype(np.float32)

    def test_floor_goal_at_image_edge_needs_the_whole_body_area(self):
        # Only about half of the body area is inside the image at these pixels.
        from jetbot.vlm.target import select_click
        floor=self.flat_floor()
        for pixel in ((0,140),(0,155),(639,140),(639,155)):
            result=select_click(floor,self.meta,pixel)
            self.assertEqual((result['status'],result['reason']),('REFUSED','goal_area_out_of_view'),pixel)
        for pixel in ((320,141),(320,155)):
            self.assertEqual(select_click(floor,self.meta,pixel)['status'],'ACCEPTED',pixel)

    def test_open_far_floor_is_not_reported_as_hidden(self):
        # Near the horizon one image row spans >10 cm of floor (seen as a false refusal in Isaac Sim).
        from jetbot.vlm.target import select_click
        floor=self.flat_floor()
        for row in range(119,141):  # about 1.9 m down to 0.6 m
            result=select_click(floor,self.meta,(320,row))
            self.assertEqual(result['status'],'ACCEPTED',(row,result['reason']))

    def test_floor_behind_an_object_is_still_hidden(self):
        from jetbot.experiments.depth import unproject
        from jetbot.vlm.target import hidden_floor
        calibration=self.meta['calibration']
        points,valid=unproject(self.depth,calibration)
        self.assertGreater(hidden_floor(np.array([1.45,.55]),.16,points,valid,calibration)[0],.5)
        self.assertEqual(hidden_floor(np.array([.65,0.]),.16,points,valid,calibration)[0],0.)

    def test_floor_goal_needs_observed_floor_under_the_body(self):
        from jetbot.experiments.depth import project
        from jetbot.vlm.target import select_click
        u,v,_=project([.65,0.,0.],self.meta['calibration'])
        only=np.full(self.depth.shape,np.inf,dtype=np.float32)
        only[v,u]=self.depth[v,u]                     # nothing but the clicked pixel
        half=self.depth.copy(); half[:,u+1:]=np.inf   # one side of the body area missing
        for depth in (only,half):
            result=select_click(depth,self.meta,(u,v))
            self.assertEqual((result['status'],result['reason']),('REFUSED','goal_floor_not_observed'))
            self.assertIsNone(result['goal_world_xy_m'])
        self.assertEqual(select_click(self.depth,self.meta,(u,v))['status'],'ACCEPTED')

    def test_refusals_give_a_reason_and_no_goal(self):
        for case,reason in (('refuse_sky','no_depth_at_pixel'),('refuse_near_object','goal_overlaps_object'),
                            ('refuse_behind_object','path_blocked')):
            result=self.pick(case)
            self.assertEqual((result['status'],result['reason']),('REFUSED',reason),case)
            self.assertIsNone(result['goal_world_xy_m'])

    def test_random_layout_is_reproducible_separated_and_selectable(self):
        from jetbot.experiments.research_cases import random_layout, polygon, clearance
        from jetbot.experiments.depth import project
        self.assertEqual(random_layout(3),random_layout(3))
        self.assertNotEqual(random_layout(1),random_layout(2))
        for seed in range(100):
            box,cylinder=random_layout(seed)
            self.assertGreater(clearance(polygon(box),polygon(cylinder)),.1)
            for item in (box,cylinder):
                self.assertGreater(float(polygon(item)[:,0].min()),.7)
                u,_,_=project([*item['center'][:2],.10],self.meta['calibration'])
                self.assertTrue(0<=u<640,seed)


if __name__=='__main__':
    unittest.main()
