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
