"""Target approach controls. Import/construct only after SimulationApp and scene setup."""
import json
import traceback


class ApproachPanel:
    TITLE = 'JetBot Target Approach'
    ACTION_OWNER = 'jetbot.approach.ui'

    def __init__(self, choose, stop):
        import omni.ui as ui
        self.ui = ui
        self.window = None
        self.menu_items = []
        self.registry = None
        self.menu = None
        self.buttons = []
        try:
            print('[APPROACH UI] creating controls after scene initialization', flush=True)
            # Keep the controls inside the streamed main window, out of saved dock layouts.
            self.window = ui.Window(self.TITLE, width=490, height=300, visible=True,
                                    flags=ui.WINDOW_FLAGS_NO_DOCKING)
            self.window.detachable = False
            self.window.set_visibility_changed_fn(self._visibility_changed)
            with self.window.frame:
                with ui.VStack(spacing=8):
                    ui.Label('Chapter 20 + 21 | recorded VLM selection', height=24)
                    self.buttons.append(ui.Button('Start: orange box (left)', height=32,
                                                  clicked_fn=lambda: choose('box')))
                    self.buttons.append(ui.Button('Start: blue cylinder (right)', height=32,
                                                  clicked_fn=lambda: choose('cylinder')))
                    self.buttons.append(ui.Button('STOP', height=32, clicked_fn=stop))
                    self.status = ui.Label('Ready. Select a target to start.', height=46, word_wrap=True)
                    self.detail = ui.Label('No intermediate obstacles. No live VLM or avoidance.',
                                           height=64, word_wrap=True)
            ui.Workspace.set_show_window_fn(self.TITLE, self.show)
            self.show()
        except Exception:
            print('[APPROACH UI] control creation failed:\n'+traceback.format_exc(), flush=True)
            self.close()
            raise
        # Menu failure must not discard an otherwise working panel.
        try:
            import omni.kit.actions.core as actions
            import omni.kit.menu.utils as menu
            self.menu = menu
            self.registry = actions.get_action_registry()
            self.registry.register_action(self.ACTION_OWNER, 'show', self.show,
                                          display_name=self.TITLE)
            self.menu_items = [menu.MenuItemDescription(name=self.TITLE,
                                onclick_action=(self.ACTION_OWNER, 'show'))]
            menu.add_menu_items(self.menu_items, 'Window')
            print('[APPROACH UI] Window menu registered', flush=True)
        except Exception:
            print('[APPROACH UI] menu registration failed:\n'+traceback.format_exc(), flush=True)

    def _visibility_changed(self, visible):
        print(f'[APPROACH UI] visible changed: {visible}', flush=True)

    def show(self, visible=True):
        if self.window is None:
            return
        self.window.visible = bool(visible)
        if visible:
            self.window.width = 490
            self.window.height = 300
            self.window.setPosition(24, 80)
            self.window.set_active(True)
        self.log_state('show' if visible else 'hide')

    def log_state(self, event):
        w = self.window
        if w is not None:
            print('[APPROACH UI] '+json.dumps({'event':event, 'visible':w.visible,
                  'x':w.position_x, 'y':w.position_y, 'width':w.width, 'height':w.height,
                  'docked':w.docked, 'workspace_registered':self.ui.Workspace.get_window(self.TITLE) is not None}),
                  flush=True)

    def close(self):
        # Teardown is isolated from the motor/watchdog cleanup in the caller.
        try:
            if self.menu_items and self.menu is not None:
                self.menu.remove_menu_items(self.menu_items, 'Window')
            if self.registry is not None:
                self.registry.deregister_action(self.ACTION_OWNER, 'show')
            self.ui.Workspace.set_show_window_fn(self.TITLE, None)
            if self.window is not None:
                self.window.destroy()
        except Exception:
            print('[APPROACH UI] cleanup failed:\n'+traceback.format_exc(), flush=True)
        finally:
            self.window = None
            self.buttons.clear()
            self.menu_items.clear()
