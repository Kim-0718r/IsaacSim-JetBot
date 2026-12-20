"""UI wiring tests only; no assertion that WebRTC has rendered the panel."""
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch
from jetbot.sim.approach_ui import ApproachPanel


class ApproachUITests(unittest.TestCase):
    def test_menu_reopens_controls_without_starting_motion_and_cleanup_unregisters(self):
        names = ['omni', 'omni.ui', 'omni.kit', 'omni.kit.actions',
                 'omni.kit.actions.core', 'omni.kit.menu', 'omni.kit.menu.utils']
        modules = {n:ModuleType(n) for n in names}
        for n, mod in modules.items():
            if '.' in n:
                parent, attr = n.rsplit('.',1)
                setattr(modules[parent],attr,mod)
        ui = modules['omni.ui']
        window = MagicMock()
        window.position_x,window.position_y,window.docked = 24,80,False
        ui.Window = MagicMock(return_value=window)
        ui.WINDOW_FLAGS_NO_DOCKING = 2097152
        ui.Workspace = MagicMock()
        ui.VStack = MagicMock()
        ui.Label = lambda text,**kw: SimpleNamespace(text=text)
        ui.Button = MagicMock()
        actions = modules['omni.kit.actions.core']
        registry = MagicMock()
        actions.get_action_registry = lambda:registry
        menu = modules['omni.kit.menu.utils']
        menu.MenuItemDescription = lambda **kw:SimpleNamespace(**kw)
        menu.add_menu_items = MagicMock()
        menu.remove_menu_items = MagicMock()
        choose,stop = MagicMock(),MagicMock()
        with patch.dict(sys.modules,modules), patch('builtins.print'):
            panel = ApproachPanel(choose,stop)
            self.assertIs(panel.window,window)
            self.assertEqual(len(panel.buttons),3)
            menu.add_menu_items.assert_called_once_with(panel.menu_items,'Window')
            choose.assert_not_called(); stop.assert_not_called()
            panel.show(False)
            self.assertFalse(window.visible)
            # Actual registered menu action must restore the existing window, not start a run.
            show = registry.register_action.call_args.args[2]
            show()
            self.assertTrue(window.visible)
            window.setPosition.assert_called_with(24,80)
            choose.assert_not_called(); stop.assert_not_called()
            ui.Button.call_args_list[0].kwargs['clicked_fn']()
            choose.assert_called_once_with('box')
            ui.Button.call_args_list[2].kwargs['clicked_fn']()
            stop.assert_called_once_with()
            panel.close()
            menu.remove_menu_items.assert_called_once()
            registry.deregister_action.assert_called_once_with(panel.ACTION_OWNER,'show')
            window.destroy.assert_called_once()
            self.assertIsNone(panel.window)


class SceneObjectTests(unittest.TestCase):
    def test_positions_from_the_robot_pose_reach_usd_as_python_floats(self):
        import importlib
        from unittest.mock import MagicMock
        import numpy as np
        names = ['omni', 'omni.usd', 'pxr', 'isaacsim', 'isaacsim.core', 'isaacsim.core.experimental',
                 'isaacsim.core.experimental.utils', 'isaacsim.core.experimental.utils.app',
                 'isaacsim.core.experimental.utils.stage', 'isaacsim.core.experimental.objects',
                 'isaacsim.core.experimental.prims', 'isaacsim.core.rendering_manager',
                 'isaacsim.core.simulation_manager', 'isaacsim.storage', 'isaacsim.storage.native']
        modules = {n:MagicMock() for n in names}

        def strict(*values):  # Like Gf.Vec3d, which refuses numpy.float32.
            if not all(type(v) is float for v in values):
                raise TypeError(f'not Python floats: {values}')
            return values
        modules['pxr'].Gf.Vec3d = modules['pxr'].Gf.Vec3f = strict
        for name, module in modules.items():
            if '.' in name:
                parent, child = name.rsplit('.', 1)
                setattr(modules[parent], child, module)
        with patch.dict(sys.modules, modules):
            sys.modules.pop('jetbot.sim.scene', None)
            scene = importlib.import_module('jetbot.sim.scene')
            position = np.array([.4, -.1], dtype=np.float32)
            for kind in ('box', 'cylinder', 'sphere'):
                scene.add_objects([{'kind':kind, 'center':[position[0], position[1], .02], 'size':[.05, .05, .04],
                                    'yaw':position[0], 'color':(.5, .5, .5)}], collide=False)
        sys.modules.pop('jetbot.sim.scene', None)


class DemoPanelTests(unittest.TestCase):
    def test_preset_selects_without_starting_and_start_is_its_own_button(self):
        ui = MagicMock()
        window = ui.Window.return_value
        window.position_x, window.position_y, window.width, window.height, window.docked = 24, 40, 680, 640, False
        omni = ModuleType('omni')
        omni.ui = ui
        buttons = {}
        ui.Button = lambda label, **kw: buttons.setdefault(label, kw['clicked_fn'])
        field = ui.StringField.return_value
        field.model.get_value_as_string.return_value = ' go to the blue cylinder '
        choose, request, reset = MagicMock(), MagicMock(), MagicMock()
        with patch.dict(sys.modules, {'omni':omni, 'omni.ui':ui}), patch('builtins.print'):
            panel = ApproachPanel(choose, MagicMock(), MagicMock(), reset, request)
            buttons['Right blue cylinder']()
            field.model.set_value.assert_called_with('go to the right blue cylinder')
            request.assert_called_once_with('go to the right blue cylinder')
            buttons['Select']()
            request.assert_called_with('go to the blue cylinder')
            choose.assert_not_called()
            buttons['Start: selected goal']()
            choose.assert_called_once_with('click')
            buttons['Reset scene']()
            reset.assert_called_once_with(0)
            panel.close()

    def test_every_preset_is_understood(self):
        from jetbot.sim.approach_ui import PRESETS
        from jetbot.vlm.target import parse_request
        self.assertEqual([parse_request(text) for _, text in PRESETS], [
            {'color':'blue', 'shape':'cylinder', 'side':None}, {'color':'blue', 'shape':'cylinder', 'side':'right'},
            {'color':'orange', 'shape':'box', 'side':None}, {'color':'green', 'shape':'box', 'side':None},
            {'color':'blue', 'shape':'cylinder', 'side':'left'}])


class LiveApprovalTests(unittest.TestCase):
    """Only the newest request's own answer may allow Start."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from jetbot.experiments.approach_test import LiveReader
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.frame = {'rgb':np.zeros((4, 4, 3), np.uint8), 'depth':np.ones((4, 4), np.float32), 'meta':{}}
        self.status = 'ACCEPTED'

        def select(frame, reads, request):
            return {'status':self.status, 'reason':None if self.status == 'ACCEPTED' else 'NONE',
                    'goal_world_xy_m':[.5, 0.], 'request':request}, []
        self.reader = LiveReader(self.folder, select=select)
        self.reader.ready = True

    def send(self, text, now=0.):
        self.reader.request(text)
        self.assertTrue(self.reader.has_work())
        self.reader.send(self.frame, 0., now)

    def answer(self, index):
        (self.folder/f'response_{index}.json').write_text('{"frame_s": 1.0, "reads": []}', encoding='utf-8')

    def test_answer_of_the_latest_request_allows_start(self):
        self.send('go to the blue cylinder')
        self.assertFalse(self.reader.can_start())
        self.answer(0)
        row = self.reader.poll(1.)[0]
        self.assertTrue(row['approved'])
        self.assertTrue(self.reader.can_start())
        self.assertEqual(self.reader.approved['selection']['click'], 0)

    def test_late_answer_after_stop_or_reset_is_discarded(self):
        for index, why in enumerate(('stop', 'reset')):
            self.send('go to the blue cylinder')
            self.reader.cancel(why)
            self.answer(index)
            row, selection, _ = self.reader.poll(1.)
            self.assertEqual((row['status'], row['reason'], selection), ('DISCARDED', why, None))
            self.assertFalse(self.reader.can_start())

    def test_start_pressed_before_the_approval_is_shown_names_nothing(self):
        self.send('go to the blue cylinder')
        self.assertIsNone(self.reader.start_token())  # Still reading.
        self.answer(0)
        self.reader.poll(1.)
        self.assertIsNone(self.reader.start_token())  # Answered but not on screen yet.
        self.reader.publish()
        self.assertEqual(self.reader.start_token(), 0)
        self.reader.request('go to the orange box')
        self.assertIsNone(self.reader.start_token())

    def test_expired_and_cancelled_answers_are_dropped_before_selection(self):
        from unittest.mock import Mock
        self.reader.select = Mock()
        self.send('go to the blue cylinder')
        self.answer(0)  # The file is there, but too late.
        self.assertEqual(self.reader.poll(1000.)[0]['status'], 'TIMEOUT')
        self.send('go to the blue cylinder', now=1000.)
        self.reader.cancel('stop')
        self.answer(1)
        self.assertEqual(self.reader.poll(1001.)[0]['status'], 'DISCARDED')
        self.reader.select.assert_not_called()
        self.assertFalse(self.reader.can_start())

    def test_quick_button_changes_keep_only_the_last_request(self):
        self.send('go to the blue cylinder')
        self.reader.request('go to the orange box')
        self.reader.request('go to the object')
        self.assertFalse(self.reader.has_work())  # One read at a time.
        self.answer(0)
        self.assertIsNone(self.reader.poll(1.)[1])
        self.assertFalse(self.reader.can_start())
        self.assertEqual(self.reader.send(self.frame, 0., 1.), 'go to the object')
        self.assertFalse(self.reader.has_work())
        self.answer(1)
        self.assertTrue(self.reader.poll(2.)[0]['approved'])

    def test_new_request_hold_and_timeout_remove_an_earlier_approval(self):
        self.send('go to the blue cylinder')
        self.answer(0)
        self.reader.poll(1.)
        self.reader.request('go to the green box')
        self.assertFalse(self.reader.can_start())
        self.reader.send(self.frame, 0., 2.)
        self.status = 'REFUSED'
        self.answer(1)
        self.assertFalse(self.reader.poll(3.)[0]['approved'])
        self.assertFalse(self.reader.can_start())
        self.send('go to the blue cylinder', now=10.)
        self.assertEqual(self.reader.poll(1000.)[0]['status'], 'TIMEOUT')
        self.assertFalse(self.reader.can_start())

    def test_measured_reads_are_never_approved(self):
        from jetbot.experiments.approach_test import LIVE_MEASURE
        self.reader.request(LIVE_MEASURE)
        for index in range(8):
            self.reader.send(self.frame, 0., 0.)
            self.answer(index)
            self.assertFalse(self.reader.poll(1.)[0]['approved'])
        self.assertFalse(self.reader.has_work())
        self.assertFalse(self.reader.can_start())

    def test_ended_worker_removes_approval_and_close_records_it(self):
        self.send('go to the blue cylinder')
        self.answer(0)
        self.reader.poll(1.)
        self.reader.child = SimpleNamespace(poll=lambda: 2, wait=lambda timeout: 2)
        with patch('builtins.print'):
            self.assertEqual(self.reader.check_worker(), 'ended')
            self.assertFalse(self.reader.can_start())
            self.reader.close('quit_button')
        self.assertEqual([e['event'] for e in self.reader.report['events']],
                         ['worker_ended', 'cleanup_begin', 'worker_stopped', 'cleanup_done'])
        self.assertTrue((self.folder/'stop').is_file())


class DetourTests(unittest.TestCase):
    def detour(self):
        from jetbot.experiments.approach_test import Detour
        return Detour({'goal_world_xy_m':[1., 0.], 'anchor_world_xyz_m':[1.3, 0., .1], 'click':0,
                       'request':'go to the blue cylinder', 'read_as':[['blue', 'cylinder']]})

    def test_legs_keep_the_approved_goal_and_need_each_outcome_in_order(self):
        d = self.detour()
        self.assertEqual(d.after_run('BLOCKED_STOP'), 'bypass')
        report = {'shortest_pass':'right', 'right':{'waypoint_world_xy_m':[.8, -.3]}}
        leg = d.waypoint_leg(report)
        self.assertEqual((leg['goal_world_xy_m'], leg['anchor_world_xyz_m'], d.goal), ([.8, -.3], None, [1., 0.]))
        self.assertEqual(d.after_run('GOAL_REACHED'), 'turn')
        self.assertTrue(d.turn_leg()['turn_only'])
        self.assertEqual(d.after_run('ALIGNED'), 'reread')
        d.phase = 'final'
        self.assertEqual(d.after_run('GOAL_REACHED'), 'done')

    def test_no_side_user_stop_or_unknown_view_holds(self):
        d = self.detour()
        self.assertIsNone(d.waypoint_leg({'shortest_pass':None}))
        for outcome in ('USER_STOP', 'UNKNOWN_STOP', 'TARGET_LOST_OR_AMBIGUOUS'):
            self.assertEqual(self.detour().after_run(outcome), 'hold')
        d.leg('waypoint', [0., 0.])
        self.assertEqual(d.after_run('BLOCKED_STOP'), 'hold')

    def test_only_the_same_object_resumes(self):
        d = self.detour()
        same = {'read_as':[['blue', 'cylinder']], 'anchor_world_xyz_m':[1.33, -.04, .1]}
        self.assertTrue(d.same_target(same))
        self.assertFalse(d.same_target({**same, 'read_as':[['green', 'box']]}))
        self.assertFalse(d.same_target({**same, 'anchor_world_xyz_m':[1.3, .4, .1]}))


class ClickViewTests(unittest.TestCase):
    def test_displayed_position_maps_to_camera_pixel_at_any_scale(self):
        from jetbot.sim.approach_ui import click_pixel
        self.assertEqual(click_pixel(100, 50, 100, 50, 640, 360), (0, 0))
        self.assertEqual(click_pixel(420, 230, 100, 50, 640, 360), (320, 180))
        self.assertEqual(click_pixel(580, 320, 100, 50, 960, 540), (320, 180))  # 150% UI scale
        self.assertIsNone(click_pixel(99, 60, 100, 50, 640, 360))
        self.assertIsNone(click_pixel(740, 60, 100, 50, 640, 360))
        self.assertIsNone(click_pixel(1, 1, 0, 0, 0, 0))

    def test_annotation_marks_the_clicked_pixel_without_changing_the_frame(self):
        import numpy as np
        from jetbot.sim.approach_ui import annotate
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        marked = annotate(frame, click=(5, 7), goal=(600, 300), bbox=[10, 10, 50, 50])
        self.assertEqual(marked[7, 5].tolist(), [255, 255, 0])
        self.assertEqual(marked[293, 593].tolist(), [0, 255, 0])
        self.assertEqual(frame.sum(), 0)
