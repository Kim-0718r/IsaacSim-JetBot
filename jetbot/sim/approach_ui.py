"""Target approach controls. Import/construct only after SimulationApp and scene setup."""
import json
import traceback
import numpy as np

IMAGE_WIDTH, IMAGE_HEIGHT = 640, 360
# Preset requests of the demo. English: Hangul renders as broken glyphs in the streamed UI.
PRESETS = (('Blue cylinder', 'go to the blue cylinder'), ('Right blue cylinder', 'go to the right blue cylinder'),
           ('Orange box', 'go to the orange box'), ('Green box (none)', 'go to the green box'),
           ('Left blue cylinder', 'go to the left blue cylinder'))


def click_pixel(x, y, left, top, width, height):
    """Map a mouse position on the displayed image to a camera pixel, whatever the UI scale."""
    if width <= 0 or height <= 0:
        return None
    nx, ny = (x-left)/width, (y-top)/height
    if not (0 <= nx < 1 and 0 <= ny < 1):
        return None
    return int(nx*IMAGE_WIDTH), int(ny*IMAGE_HEIGHT)


def annotate(rgb, click=None, goal=None, bbox=None):
    """Copy of the frame with the clicked pixel (cross), goal (square) and object box drawn."""
    image = np.ascontiguousarray(rgb[..., :3]).copy()
    height, width = image.shape[:2]

    def paint(u0, v0, u1, v1, color):
        image[max(v0, 0):max(min(v1, height), 0), max(u0, 0):max(min(u1, width), 0)] = color

    def outline(u0, v0, u1, v1, color):
        for edge in ((u0, v0, u1, v0+2), (u0, v1-2, u1, v1), (u0, v0, u0+2, v1), (u1-2, v0, u1, v1)):
            paint(*edge, color)

    if bbox is not None:
        outline(*bbox, (255, 255, 255))
    if goal is not None:
        u, v = goal
        outline(u-7, v-7, u+8, v+8, (0, 255, 0))
    if click is not None:
        u, v = click
        paint(u-9, v, u+10, v+1, (255, 255, 0))
        paint(u, v-9, u+1, v+10, (255, 255, 0))
    return image


class ApproachPanel:
    TITLE = 'JetBot Target Approach'
    ACTION_OWNER = 'jetbot.approach.ui'

    def __init__(self, choose, stop, click=None, reset=None, request=None, presets=None, new_layout=False, quit=None):
        """With click/reset callbacks the panel shows the camera frame to pick a destination.

        With a request callback instead, the destination is picked by a typed or preset request.
        """
        import omni.ui as ui
        self.ui = ui
        self.window = None
        self.menu_items = []
        self.registry = None
        self.menu = None
        self.buttons = []
        self.provider = self.image = None
        self.field = None
        self.presets = presets or PRESETS
        self.new_layout = new_layout
        self.size = (490, 300) if click is None else (660, 630)
        if request is not None:
            self.size = (680, 640 if quit is None else 680)
        try:
            print('[APPROACH UI] creating controls after scene initialization', flush=True)
            # Keep the controls inside the streamed main window, out of saved dock layouts.
            self.window = ui.Window(self.TITLE, width=self.size[0], height=self.size[1], visible=True,
                                    flags=ui.WINDOW_FLAGS_NO_DOCKING)
            self.window.detachable = False
            self.window.set_visibility_changed_fn(self._visibility_changed)
            with self.window.frame:
                with ui.VStack(spacing=8):
                    if request is not None:
                        self._request_view(request, choose, reset)
                    elif click is None:
                        ui.Label('Chapter 20 + 21 | recorded VLM selection', height=24)
                        self.buttons.append(ui.Button('Start: orange box (left)', height=32,
                                                      clicked_fn=lambda: choose('box')))
                        self.buttons.append(ui.Button('Start: blue cylinder (right)', height=32,
                                                      clicked_fn=lambda: choose('cylinder')))
                    else:
                        self._click_view(click, choose, reset)
                    self.buttons.append(ui.Button('STOP', height=32, clicked_fn=stop))
                    if quit is not None:
                        self.buttons.append(ui.Button('Quit (close Isaac Sim)', height=28, clicked_fn=quit))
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

    def _click_view(self, click, choose, reset):
        ui = self.ui
        ui.Label('Click an object or the floor, check the goal, then Start', height=24)
        self.provider = ui.ByteImageProvider()
        self.image = ui.ImageWithProvider(self.provider, width=IMAGE_WIDTH, height=IMAGE_HEIGHT,
                                          fill_policy=ui.IwpFillPolicy.IWP_STRETCH)

        def pressed(x, y, button, modifier):
            if button != 0:
                return
            w = self.image
            pixel = click_pixel(x, y, w.screen_position_x, w.screen_position_y,
                                w.computed_width, w.computed_height)
            if pixel is not None:
                click(pixel)

        self.image.set_mouse_pressed_fn(pressed)
        self.buttons.append(ui.Button('Start: selected goal', height=32, clicked_fn=lambda: choose('click')))
        with ui.HStack(height=32, spacing=8):
            self.buttons.append(ui.Button('Reset (same layout)', clicked_fn=lambda: reset(0)))
            self.buttons.append(ui.Button('New random layout', clicked_fn=lambda: reset(1)))

    def _request_view(self, request, choose, reset):
        ui = self.ui
        ui.Label('1) Select a request   2) Check the marked goal   3) Start', height=24)
        self.provider = ui.ByteImageProvider()
        self.image = ui.ImageWithProvider(self.provider, width=512, height=288,
                                          fill_policy=ui.IwpFillPolicy.IWP_STRETCH)
        with ui.HStack(height=30, spacing=8):
            self.field = ui.StringField()
            self.field.model.set_value(self.presets[0][1])
            self.buttons.append(ui.Button('Select', width=110, clicked_fn=lambda: request(self.request_text())))

        def preset(text):
            self.field.model.set_value(text)
            request(text)

        with ui.HStack(height=28, spacing=4):
            for label, text in self.presets:
                self.buttons.append(ui.Button(label, clicked_fn=lambda text=text: preset(text)))
        with ui.HStack(height=32, spacing=8):
            self.buttons.append(ui.Button('Start: selected goal', clicked_fn=lambda: choose('click')))
            self.buttons.append(ui.Button('Reset scene', width=150, clicked_fn=lambda: reset(0)))
            if self.new_layout:
                self.buttons.append(ui.Button('New layout', width=130, clicked_fn=lambda: reset(1)))

    def request_text(self):
        return self.field.model.get_value_as_string().strip()

    def set_image(self, rgb):
        rgba = np.dstack((rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)))
        self.provider.set_bytes_data(rgba.ravel().tolist(), [rgb.shape[1], rgb.shape[0]])

    def _visibility_changed(self, visible):
        print(f'[APPROACH UI] visible changed: {visible}', flush=True)

    def show(self, visible=True):
        if self.window is None:
            return
        self.window.visible = bool(visible)
        if visible:
            self.window.width, self.window.height = self.size
            self.window.setPosition(24, 80 if self.image is None else 40)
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
