"""Recreate chapter 21 scene and approach a recorded VLM-selected target. No live VLM."""
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from datetime import datetime
from time import perf_counter, sleep
import numpy as np
from jetbot.paths import COMPARISON_CAPTURES
from jetbot.experiments.depth import digest, unproject, project
from jetbot.experiments.research_cases import (obj, polygon, robot_polygon, clearance, random_layout,
                                            color_layout, detour_scene, waypoint_obstacle, DEMO_SEED, DEMO_CAPTURE, write_atomic)
from jetbot.sim.navigation import CommandLease, local_gate, FrameGuard, bypass_candidates, TurnMemory
from jetbot.sim.approach import (match_target, goal_command, observed_clearance, CRUISE_WHEEL_RAD_S,
                                 FINAL_WHEEL_RAD_S, SLOWDOWN_DISTANCE_M, GOAL_TOLERANCE_M)
from jetbot.vlm.target import (proposals, localize, select_click, select_from_reading, candidate_anchor,
                               candidate_appearance)

CAPTURE = COMPARISON_CAPTURES/'20261129_175656_220050_research'
REPORT = CAPTURE/'20261129_184148_035021_targets'/'results.json'
REQUESTS = {'box': '주황색 상자로 가', 'cylinder': '파란 원기둥으로 가'}
# One advance() is 1/30 simulation second. The wheels keep their command between
# observations; the lease outlives one pulse only slightly, so a missing renewal stops them.
PULSE_STEPS, PULSE_LEASE_S = 4, .20


def motion_key(action, right):
    """Only an unchanged motion (same action, same turn direction) is carried over."""
    return action, int(np.sign(right)) if action == 'TURN' else 0


def load_selection(key):
    report = json.loads(REPORT.read_text(encoding='utf-8'))
    if not report.get('complete') or report['geometry_sha256'] != digest(CAPTURE/'static_geometry.json'):
        raise ValueError('Missing or changed chapter 21 calibration/report')
    rows = [r for r in report['results'] if r['request'] == REQUESTS[key]
            and r['image'] == 'targets.png' and not r.get('fault')]
    if len(rows) != 1 or rows[0]['status'] != 'SELECTED':
        raise ValueError('No unique successful recorded VLM selection')
    row = rows[0]
    if row['rgb_sha256'] != digest(CAPTURE/'targets.png') or row['depth_sha256'] != digest(CAPTURE/'targets_depth.npy'):
        raise ValueError('Source RGB/depth changed')
    anchor = np.asarray(row['localization']['surface_world_xyz_m'], dtype=float)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError('Invalid target anchor')
    return row, anchor


# Simulation-only stop tests: name -> expected trial outcome.
STOP_SCENARIOS = {'stop_forward':'USER_STOP', 'stop_turn':'USER_STOP', 'blocked':'BLOCKED_STOP',
                  'unknown':'UNKNOWN_STOP', 'delay':'STALE_DECISION', 'duplicate':'STALE_DECISION',
                  'lease_expiry':'GOAL_REACHED', 'blocked_sphere':'BLOCKED_STOP', 'blocked_purple':'BLOCKED_STOP'}
# Obstacles that appear ahead mid-run: (kind, size, colour). The gate sees depth only.
STOP_OBSTACLES = {'blocked':('box',(.04,.08,.04),(.5,.5,.5)), 'blocked_sphere':('sphere',(.05,.05,.05),(.9,.7,.02)),
                  'blocked_purple':('cylinder',(.06,.06,.045),(.3,.03,.55))}


class FaultScenario:
    """One injected stop condition and what the wheels did after it."""
    def __init__(self, name):
        self.name, self.expected = name, STOP_SCENARIOS[name]
        self.pulses = {'FORWARD':0, 'TURN':0}
        self.trigger = None
        self.samples = []

    def ready(self, action):
        """Inject only after two pulses of the motion under test, so the robot is rolling."""
        wanted = 'TURN' if self.name == 'stop_turn' else 'FORWARD'
        return self.trigger is None and action == wanted and self.pulses[wanted] >= 2

    def fire(self, sim_s, position):
        self.trigger = {'sim_s':sim_s, 'position':[float(v) for v in position[:2]]}

    def record(self, sim_s, command, actual, position):
        if self.trigger is not None:
            self.samples.append({'sim_s':sim_s, 'command':list(command), 'actual':list(actual),
                                 'position':[float(v) for v in position[:2]]})

    def summary(self):
        report = {'name':self.name, 'expected_outcome':self.expected, 'trigger':self.trigger,
                  'command_zero_after_sim_s':None, 'wheels_stopped_after_sim_s':None,
                  'distance_until_wheels_stopped_m':None, 'restarted':False}
        zero = None
        for i, s in enumerate(self.samples):
            if zero is None and not any(s['command']):
                zero = i
                report['command_zero_after_sim_s'] = s['sim_s']-self.trigger['sim_s']
            if zero is None:
                continue
            if any(s['command']):
                report['restarted'] = True
            if report['wheels_stopped_after_sim_s'] is None and max(map(abs, s['actual'])) <= .1:
                report['wheels_stopped_after_sim_s'] = s['sim_s']-self.trigger['sim_s']
                report['distance_until_wheels_stopped_m'] = math.dist(s['position'], self.trigger['position'])
        return report

    def passed(self, outcome, stopped, overlaps):
        report = self.summary()
        # An expired lease stops once, then a fresh observation is expected to resume.
        restart_ok = report['restarted'] == (self.name == 'lease_expiry')
        return (outcome == self.expected and stopped and overlaps == 0 and restart_ok
                and report['wheels_stopped_after_sim_s'] is not None)


# Automatic checks of the random-placement mode: fixed seeds, pixels handed to select_click.
RANDOM_SEEDS = (1, 2, 3)
RANDOM_CASES = ('object_box', 'object_cylinder', 'floor',
                'refuse_sky', 'refuse_near_object', 'refuse_behind_object')


def auto_pixel(case, items, depth, meta, variant=0):
    """Pixel for one automatic case. Ground truth only chooses where to click, never where to drive."""
    origin = np.asarray(meta['position'], dtype=float)[:2]
    calibration = meta['calibration']

    def pixel(xy, height=0.):
        projected = project([xy[0], xy[1], height], calibration)
        if projected is None:
            return None
        u, v, _ = projected
        return (u, v) if 0 <= u < calibration['width'] and 0 <= v < calibration['height'] else None

    if case == 'refuse_sky':
        return (calibration['width']//2, 5)
    if case.startswith('object_'):
        item = next(i for i in items if i['kind'] == case.split('_')[1])
        return pixel(item['center'], .10)  # The centre projects onto the near surface.
    if case == 'floor':
        points = [(.65,0.),(.60,.15),(.60,-.15),(.75,0.),(.55,0.),(.70,.25),(.70,-.25)]
        for ahead, side in points[variant:]+points[:variant]:  # A different spot per seed.
            found = pixel(origin+[ahead, side])
            if found and select_click(depth, meta, found)['status'] == 'ACCEPTED':
                return found
        return None
    center = np.asarray(items[0]['center'])[:2]
    if case == 'refuse_near_object':  # Visible floor just in front of the box.
        return pixel(center-.28*(center-origin)/np.linalg.norm(center-origin))
    # Visible floor beyond the box, past its outer side: the straight approach clips the box.
    half = items[0]['size'][1]/2
    far = center[0]+.2
    slope = (abs(center[1])+half+.03)/(center[0]-half)
    return pixel((far, math.copysign(slope*far, center[1])))


def load_demo_reading(name=True):
    """(reading path, reading, objects, preset requests). True is the fixed seed-1 demo;
    a name picks that scene of the newest recognition capture."""
    if name is True:
        path, items, presets = COMPARISON_CAPTURES/DEMO_CAPTURE/'demo_reading.json', random_layout(DEMO_SEED), None
        hint = '"jetbot_approach.py read"'
    else:
        folders = sorted(COMPARISON_CAPTURES.glob('*_recognition_scenes'))
        if not folders:
            raise ValueError('No new scenes captured. Run "jetbot_approach_test.py new_scenes" first.')
        scenes = json.loads((folders[-1]/'scenes.json').read_text(encoding='utf-8'))
        scene = next((s for s in scenes if s['name'] == name), None)
        if scene is None:
            raise ValueError(f'Unknown scene {name}. Choose one of: {", ".join(s["name"] for s in scenes)}')
        path, items = folders[-1]/f'demo_reading_{name}.json', scene['items']
        presets = tuple((r['text'][len('go to the '):], r['text']) for r in scene['requests'])
        hint = '"jetbot_approach_test.py recognize"'
    if not path.is_file():
        raise ValueError(f'No saved VLM reading: {path}. Run {hint} with the VLM Python first.')
    reading = json.loads(path.read_text(encoding='utf-8'))
    if not reading.get('candidates') or (name is True and reading.get('seed') != DEMO_SEED):
        raise ValueError(f'Saved VLM reading does not belong to the demo scene: {path}')
    return path, reading, items, presets


def same_destination(before, after):
    """Start is valid only if the newest frame still gives the approved object and goal."""
    return (after['status'] == 'ACCEPTED'
            and np.linalg.norm(np.subtract(after['anchor_world_xyz_m'][:2], before['anchor_world_xyz_m'][:2])) < .05
            and np.linalg.norm(np.subtract(after['goal_world_xy_m'], before['goal_world_xy_m'])) < .05)


VLM_PYTHON = Path(r'C:\Users\tomo7\Desktop\kimstudy\AI_PROJECT\vlm_experiment\.venv-custom-eval\Scripts\python.exe')
GPU_READS, GPU_LIMIT_S = 8, 420.
# Live reading with the WebRTC stream on: 2B reads a stationary frame, an approved Start drives.
LIVE_SEED, LIVE_ANSWER_LIMIT_S, LIVE_MEASURE = 23, 90., 'measure 8 reads'
LIVE_PRESETS = (('Blue cylinder', 'go to the blue cylinder'), ('Orange box', 'go to the orange box'),
                ('Green box (none)', 'go to the green box'), ('Object (ambiguous)', 'go to the object'),
                ('Measure 8 reads', LIVE_MEASURE))


def live_reading(candidates, rgb, reads):
    """Saved-reading rows for the very frame the worker was given (same depth, same order)."""
    if len(candidates) != len(reads):
        return None
    return [{'anchor':candidate_anchor(c).tolist(), 'appearance':candidate_appearance(rgb, c), 'objects':r['objects']}
            for c, r in zip(candidates, reads)]


def vlm_environment(environ):
    """The VLM process must not inherit Isaac Sim's Python paths or libraries."""
    clean = {k:v for k, v in environ.items() if k.upper() not in ('PYTHONPATH', 'PYTHONHOME')}
    for key in [k for k in clean if k.upper() == 'PATH']:
        clean[key] = os.pathsep.join(p for p in clean[key].split(os.pathsep) if 'issacsim' not in p.lower())
    clean['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'
    return clean


def gpu_used_mib():
    """Total GPU memory in use by every process, or None."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


COLOR_PRESETS = (('Green box', 'go to the green box'), ('Red cylinder', 'go to the red cylinder'),
                 ('Yellow sphere', 'go to the yellow sphere'), ('Blue box', 'go to the blue box'),
                 ('Object (ambiguous)', 'go to the object'))
# Live variants: how one layout is built. None is the orange box and blue cylinder.
LIVE_LAYOUTS = {None:random_layout, 'colors':color_layout,
                'detour':lambda seed: detour_scene(), 'blocked':lambda seed: detour_scene(blocked=True),
                'left':lambda seed: detour_scene(mirror=True), 'waypoint':lambda seed: detour_scene()}
DETOUR_VARIANTS = ('detour', 'blocked', 'left', 'waypoint')
# Largest move of the visible surface still taken as the same target from a new viewpoint.
SAME_TARGET_M = .15


class Detour:
    """One approved target behind an obstacle: stop, side waypoint, face it, read again, approach.

    Only BLOCKED_STOP of the approved approach opens a detour, only a side whose first leg passes
    is driven, and the last leg needs its own fresh 2B approval of the same object.
    """

    def __init__(self, selection):
        self.goal = list(selection['goal_world_xy_m'])  # The approved stop point; never replaced by a waypoint.
        self.anchor = list(selection['anchor_world_xyz_m'])
        self.request, self.read_as = selection['request'], selection['read_as']
        self.click, self.phase, self.waypoint = selection['click'], 'approach', None
        self.memory = TurnMemory()  # What the turns of this detour are judged from.

    def after_run(self, outcome):
        """Next step for the outcome of the current leg: 'bypass', 'turn', 'reread', 'done' or 'hold'."""
        step = {('approach', 'BLOCKED_STOP'):'bypass', ('waypoint', 'GOAL_REACHED'):'turn',
                ('turn', 'ALIGNED'):'reread'}.get((self.phase, outcome))
        if step:
            return step
        return 'done' if outcome == 'GOAL_REACHED' and self.phase in ('approach', 'final') else 'hold'

    def leg(self, phase, goal, **extra):
        """A floor destination driven under the approval the user already gave."""
        self.phase = phase
        return {'status':'ACCEPTED', 'reason':None, 'kind':phase, 'goal_world_xy_m':list(goal),
                'anchor_world_xyz_m':None, 'bbox_xyxy':None, 'pixel_uv':None, 'request':self.request,
                'click':self.click, 'auto':True, **extra}

    def waypoint_leg(self, report):
        side = report['shortest_pass']
        if side is None:
            return None
        self.waypoint = report[side]['waypoint_world_xy_m']
        return self.leg('waypoint', self.waypoint, side=side)

    def turn_leg(self):
        return self.leg('turn', self.anchor[:2], turn_only=True)

    def same_target(self, selection):
        return (selection['read_as'] == self.read_as
                and np.linalg.norm(np.subtract(selection['anchor_world_xyz_m'][:2], self.anchor[:2])) <= SAME_TARGET_M)


def live_select(frame, reads, request, allow_blocked=False):
    """(selection, rows) for the very frame the 2B process read."""
    candidates, _ = proposals(frame['depth'], frame['meta'])
    rows = live_reading(candidates, frame['rgb'], reads)
    if rows is None:
        return {'status':'REFUSED', 'reason':'candidate_count_mismatch', 'kind':'object', 'pixel_uv':None,
                'goal_world_xy_m':None, 'anchor_world_xyz_m':None, 'bbox_xyxy':None, 'request':request}, None
    return select_from_reading(frame['depth'], frame['meta'], rows, request, frame['rgb'],
                               allow_blocked=allow_blocked), rows


class LiveReader:
    """2B requests of one live session and the only approval Start may use.

    One read is in flight at a time and only the latest request waits behind it. STOP, reset, a new
    request, a timeout or a dead worker cancel the approval; an answer to a cancelled read is
    recorded as discarded and can never start the robot. No motor command exists here.
    """

    def __init__(self, folder, select=live_select):
        self.folder, self.select = folder, select
        self.next = self.flight = self.approved = self.child = self.output = None
        self.measure = self.sent = 0
        self.shown = None  # Index of the approval the panel is showing; Start may only name this one.
        self.allow_blocked = False  # Detour test only.
        self.ready = self.dead = False
        self.why = 'nothing_selected'  # Why there is no approval.
        self.report = {'model':'Qwen/Qwen2-VL-2B-Instruct', 'webrtc':True, 'viewport_updates':True, 'load_s':None,
                       'gpu_before_model_mib':None, 'gpu_used_peak_mib':None, 'idle_step_max_s':None,
                       'reading_step_max_s':None, 'timeouts':0, 'max_wheel_command_while_reading_rad_s':0.,
                       'events':[], 'reads':[], 'runs':[], 'detours':[]}

    def save(self):
        write_atomic(self.folder/'live.json', json.dumps(self.report, ensure_ascii=False, indent=2))

    def log(self, event, **data):
        row = {'time':datetime.now().isoformat(timespec='milliseconds'), 'event':event, **data}
        self.report['events'].append(row)
        print('[LIVE] '+json.dumps(row), flush=True)
        self.save()

    def cancel(self, why):
        """Drop the approval, the waiting request and the meaning of the read in flight."""
        self.approved, self.shown, self.next, self.measure, self.why = None, None, None, 0, why
        if self.flight is not None:
            self.flight['valid'] = False

    def request(self, text):
        self.cancel('new_request_not_answered')
        if text == LIVE_MEASURE:
            self.measure = 8  # Timing only; a measured read is never approved.
        else:
            self.next = text

    def has_work(self):
        return self.ready and not self.dead and self.flight is None and (self.next is not None or self.measure > 0)

    def can_start(self):
        return (self.approved is not None and not self.dead and self.flight is None
                and self.next is None and not self.measure)

    def publish(self):
        """Call once the panel shows the approval."""
        self.shown = self.approved['selection']['click'] if self.approved else None

    def start_token(self):
        """The approval a Start press refers to, or None: a press never waits for a later answer."""
        return self.shown if self.can_start() and self.shown == self.approved['selection']['click'] else None

    def send(self, frame, sim_s, now):
        """Hand the waiting request and its stationary frame to the 2B process."""
        measure = self.next is None
        if measure:
            self.measure -= 1
        request, self.next = ('go to the blue cylinder' if measure else self.next), None
        np.savez(self.folder/f'request_{self.sent}.npz', rgb=frame['rgb'], depth=frame['depth'])
        meta = {**frame['meta'], 'sim_s':sim_s, 'request':request}
        write_atomic(self.folder/f'request_{self.sent}.json', json.dumps(meta))
        self.flight = {'index':self.sent, 'request':request, 'frame':frame, 'sim_s':sim_s, 'sent':now,
                       'measure':measure, 'valid':True, 'steps':[], 'allow_blocked':self.allow_blocked}
        self.sent += 1
        return request

    def poll(self, now):
        """None, or (row, selection, frame); selection is None for a timeout or a discarded answer.

        A cancelled or expired answer is dropped before any selection is computed.
        """
        flight = self.flight
        if flight is None:
            return None
        row = {'index':flight['index'], 'request':flight['request'], 'sim_s':flight['sim_s']}
        answer = self.folder/f"response_{flight['index']}.json"
        expired = now-flight['sent'] > LIVE_ANSWER_LIMIT_S
        if not answer.is_file() and not expired:
            return None
        if expired:  # Even if the file has arrived meanwhile.
            self.report['timeouts'] += 1
            self.cancel('timeout')
            row.update(status='TIMEOUT', approved=False)
            selection = None
        elif not flight['valid']:  # Cancelled while the model was reading.
            row.update(status='DISCARDED', reason=self.why, approved=False, answer_s=now-flight['sent'])
            selection = None
        else:
            response = json.loads(answer.read_text(encoding='utf-8'))
            selection, rows = self.select(flight['frame'], response['reads'], flight['request'],
                                          **({'allow_blocked':True} if flight['allow_blocked'] else {}))
            steps = flight['steps']
            row.update(answer_s=now-flight['sent'], worker_frame_s=response['frame_s'], readings=response['reads'],
                       status=selection['status'], reason=selection['reason'],
                       candidate_id=selection.get('candidate_id'), goal_world_xy_m=selection['goal_world_xy_m'],
                       rgb_sha256=hashlib.sha256(flight['frame']['rgb'].tobytes()).hexdigest(),
                       depth_sha256=hashlib.sha256(flight['frame']['depth'].tobytes()).hexdigest(),
                       steps=len(steps), step_max_s=max(steps, default=None),
                       step_median_s=float(np.median(steps)) if steps else None, approved=False)
            self.report['reading_step_max_s'] = max(self.report['reading_step_max_s'] or 0., row['step_max_s'] or 0.)
            if selection['status'] == 'ACCEPTED' and not flight['measure']:
                row['approved'] = True
                self.approved = {'selection':{**selection, 'click':flight['index']}, 'rows':rows}
                self.why = 'approved'
            else:
                self.why = 'measurement_read' if flight['measure'] else f"held_{selection['reason']}"
        self.flight = None
        self.report['reads'].append(row)
        self.save()
        return row, selection, flight['frame']

    def start(self, popen=subprocess.Popen):
        """Start the 2B process. It leaves by itself once the heartbeat stops."""
        (self.folder/'plan.json').write_text(json.dumps({'reads':None, 'heartbeat':True}), encoding='utf-8')
        (self.folder/'heartbeat').write_text('start', encoding='utf-8')
        self.report['gpu_before_model_mib'] = gpu_used_mib()
        self.output = (self.folder/'worker.log').open('w', encoding='utf-8')
        script = Path(__file__).resolve().parents[2]/'jetbot_approach_test.py'
        self.child = popen([str(VLM_PYTHON), '-B', '-u', str(script), 'gpu_worker', str(self.folder)],
                           stdout=self.output, stderr=subprocess.STDOUT, env=vlm_environment(os.environ))
        self.log('worker_started', pid=getattr(self.child, 'pid', None))

    def check_worker(self):
        """'ready' or 'ended' once when the 2B process changes state, else None."""
        if self.dead or self.child is None:
            return None
        code = self.child.poll()
        if code is not None:
            self.dead = True
            self.cancel('worker_ended')
            self.flight = None
            self.log('worker_ended', exit_code=code)
            return 'ended'
        if not self.ready and (self.folder/'ready.json').is_file():
            self.ready = True
            self.report['load_s'] = json.loads((self.folder/'ready.json').read_text(encoding='utf-8'))['load_s']
            self.log('ready')
            return 'ready'
        return None

    def close(self, why):
        """Stop our own worker and record how it went."""
        self.log('cleanup_begin', why=why)
        self.cancel('session_closed')
        write_atomic(self.folder/'stop', 'stop')
        if self.child is not None:
            how = 'exited'
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.child.kill()  # Our own worker only.
                how = 'killed'
            self.log('worker_stopped', how=how, exit_code=self.child.poll())
        if self.output is not None:
            self.output.close()
        self.log('cleanup_done')


class TimelineInterrupted(RuntimeError):
    pass


def main(auto_targets=(), scenarios=(), click_mode=False, seeds=(), capture_scenes=(), demo=False, gpu_share=False, live=False):
    # Validate saved selections before starting GPU simulation. Does not load torch/Qwen.
    selections = {key: load_selection(key) for key in REQUESTS}
    manifest = json.loads((CAPTURE/'static_manifest.json').read_text(encoding='utf-8'))
    items = next(c['objects'] for c in manifest if c['name'] == 'targets')
    reading_path, reading, demo_items, presets = load_demo_reading(demo) if demo else (None, None, None, None)
    from jetbot.sim.runtime import create_app
    _, app = create_app()
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from jetbot.sim.approach_ui import ApproachPanel, annotate
    from jetbot.sim.scene import (build_scene, app_utils, enable_extension, RenderingManager,
                                  SimulationManager, IsaacEvents, ROBOT_PATH, ViewportManager, add_objects)
    from jetbot.sim.drive import JetbotDrive, read_pose
    from jetbot.sim.camera import make_front_camera, read_rgb, read_depth, depth_calibration
    import omni.timeline
    timeline = omni.timeline.get_timeline_interface()
    # Queue entries: (target key, stop scenario or (seed, case) in the random-placement mode).
    queue = [(key, None) for key in auto_targets]+[('box', name) for name in scenarios]
    queue += [('click', (seed, case)) for seed in seeds for case in RANDOM_CASES]
    click_mode = click_mode or bool(seeds) or demo or live
    variant = live if isinstance(live, str) else None
    layout = LIVE_LAYOUTS[variant] if live else random_layout
    seed, scene_items = LIVE_SEED if live else DEMO_SEED if demo is True else 1, items
    if click_mode:
        scene_items = demo_items if demo else layout(seed)
    detour = None  # Side detour of the approved target, only in the detour variants.
    snapshot = job = session = None  # Captured frame and the destination chosen from it.
    clicks = 0
    no_job = 'no_click_yet'  # Why Start has nothing to run.
    fault = None
    aborted = False
    suite = None
    suite_results = []
    if queue:
        suite = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_approach_suite')
        suite.mkdir(parents=True)
    lease = CommandLease()
    callback = None
    drive = None
    pending = {'target': None, 'stop': False, 'busy': False, 'click': None, 'reset': None,
               'request': None, 'quit': False, 'token': None}
    panel = None  # Strong owner for window, widgets, menu and callbacks until shutdown.
    reader = beat_stop = None  # Live mode: requests/approval and the heartbeat thread's stop flag.
    samples, idle_steps = [], []

    def choose(key):
        if not pending['busy']:
            if reader is not None and key == 'click':
                token = reader.start_token()
                if token is None:  # Pressed before an approval was on screen: ignored, not remembered.
                    record_ui({'event':'start', 'status':'IGNORED', 'reason':reader.why})
                    detail.text = 'Start ignored: nothing approved on screen. Press again after APPROVED.'
                    return
                pending['token'] = token
            pending.update(target=key, stop=False)

    def cancel_approval(why):
        nonlocal detour
        if reader is not None:
            if detour is not None:
                finish_detour(f'cancelled_{why}')
            reader.cancel(why)
            pending['target'] = None

    def finish_detour(outcome):
        nonlocal detour
        reader.report['detours'][-1]['outcome'] = outcome
        reader.save()
        detour = None

    def quit_app():
        stop()
        pending['quit'] = True

    def record_ui(event):
        """Clicks, Start presses, resets and run results of one UI session, in order."""
        nonlocal session
        if session is None:
            session = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_click_session')
            session.mkdir(parents=True)
        with (session/'clicks.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps({'time':datetime.now().isoformat(timespec='milliseconds'), 'seed':seed, **event})+'\n')

    def clicked(pixel):
        if not pending['busy']:
            pending['click'] = pixel
        else:
            record_ui({'event':'click', 'status':'IGNORED', 'reason':'run_in_progress', 'pixel_uv':list(pixel)})

    def requested(text):
        if not pending['busy']:
            cancel_approval('new_request_not_answered')
            pending['request'] = text
        else:
            record_ui({'event':'request', 'status':'IGNORED', 'reason':'run_in_progress', 'request':text})

    def reset(seed_step):
        if not pending['busy']:
            cancel_approval('reset')
            pending.update(reset=seed_step, stop=False, request=None)
        else:
            record_ui({'event':'reset', 'status':'IGNORED', 'reason':'run_in_progress'})

    def stop():
        pending['stop'] = True
        cancel_approval('stop')
        lease.stop()
        if drive is not None:
            drive.stop()

    def advance(n=1):
        for _ in range(n):
            if not app.is_running() or app.is_exiting():
                raise RuntimeError('Application closed')
            if not timeline.is_playing():
                lease.stop(); drive.stop()
                raise TimelineInterrupted('Timeline stopped/paused; start a new trial to rebuild physics references')
            SimulationManager.step(); RenderingManager.render(); app.update()
            if fault is not None and fault.trigger is not None:
                fault.record(SimulationManager.get_simulation_time(), drive._targets[0].tolist(),
                             robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0].tolist(),
                             read_pose(robot)[0])
            if not timeline.is_playing():
                lease.stop(); drive.stop()
                raise TimelineInterrupted('Timeline stopped during UI update; physics references must be rebuilt')

    def watchdog(dt, context):
        if not timeline.is_playing():
            lease.stop(); drive.stop()
            return
        if pending['stop'] or not lease.active(SimulationManager.get_simulation_time(), perf_counter()):
            drive.stop()
        drive.apply_targets(dt, context)

    def setup():
        nonlocal drive, callback
        lease.stop()
        if drive is not None:
            drive.stop()
        if callback is not None:
            SimulationManager.deregister_callback(callback)
            callback = None
        app_utils.stop()
        robot = build_scene()
        drive = JetbotDrive(robot)
        stage, camera, sensor = make_front_camera(include_depth=True)
        add_objects(scene_items)
        ViewportManager.set_camera_view('/OmniverseKit_Persp', eye=[1.6,-1.9,1.5], target=[.6,0,.1])
        app_utils.play()
        callback = SimulationManager.register_callback(watchdog, IsaacEvents.POST_PHYSICS_STEP)
        advance(120)
        p, y = read_pose(robot)
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(ROBOT_PATH)).ComputeAlignedRange()
        footprint = {'front':float(bounds.GetMax()[0]-p[0]), 'rear':float(bounds.GetMin()[0]-p[0]),
                     'width':float(bounds.GetMax()[1]-bounds.GetMin()[1])}
        return robot, stage, camera, sensor, footprint

    def capture():
        """RGB, depth, calibration and pose of one stationary moment; clicks refer to these only."""
        lease.stop(); drive.stop(); advance(6)
        p, yaw = read_pose(robot)
        rgb = read_rgb(sensor)
        if rgb is None:
            raise RuntimeError('RGB frame unavailable')
        return {'rgb':rgb, 'depth':read_depth(sensor),
                'meta':{'position':p.tolist(), 'yaw':yaw, 'footprint':footprint,
                        'calibration':depth_calibration(stage, camera)}}

    def marks(selection):
        """Clicked pixel, computed goal and object box drawn on the captured frame."""
        goal_pixel = None
        if selection['goal_world_xy_m'] is not None:
            u, v, _ = project(selection['goal_world_xy_m']+[0.], snapshot['meta']['calibration'])
            goal_pixel = (u, v)
        return annotate(snapshot['rgb'], selection['pixel_uv'], goal_pixel, selection['bbox_xyxy'])

    def share_gpu():
        """Robot stays stopped; the 2B model reads live frames in its own process while we render."""
        folder = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_gpu_share')
        folder.mkdir(parents=True)
        (folder/'plan.json').write_text(json.dumps({'reads':GPU_READS}), encoding='utf-8')
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False  # Only the robot's RGB and depth sensor keep rendering.
        samples, stop_sampling = [], threading.Event()

        def sample():
            while not stop_sampling.wait(.5):
                used = gpu_used_mib()
                if used is not None:
                    samples.append(used)

        def timed_step(times):
            mark = perf_counter()
            advance()
            times.append(perf_counter()-mark)

        report = {'complete':False, 'passed':False, 'model':'Qwen/Qwen2-VL-2B-Instruct', 'reads_wanted':GPU_READS,
                  'livestream':False, 'viewport_updates':viewport is None, 'motor_commands':False}
        child, log = None, None
        sampler = threading.Thread(target=sample, daemon=True)
        try:
            start, _ = read_pose(robot)
            before_alone = gpu_used_mib()
            sampler.start()
            alone = []
            for _ in range(150):
                timed_step(alone)
            report['alone'] = {'gpu_used_mib':max(samples, default=before_alone), 'step_median_s':float(np.median(alone)),
                               'step_max_s':max(alone)}
            samples.clear()
            log = (folder/'worker.log').open('w', encoding='utf-8')
            script = Path(__file__).resolve().parents[2]/'jetbot_approach_test.py'
            child = subprocess.Popen([str(VLM_PYTHON), '-B', '-u', str(script), 'gpu_worker', str(folder)],
                                     stdout=log, stderr=subprocess.STDOUT, env=vlm_environment(os.environ))
            began, sim_began, shared, frames_sent, wheel_max = perf_counter(), SimulationManager.get_simulation_time(), [], 0, 0.
            while child.poll() is None and perf_counter()-began < GPU_LIMIT_S:
                timed_step(shared)
                wheel_max = max(wheel_max, float(np.max(np.abs(drive._targets[0]))))
                ready = (folder/'ready.json').is_file()
                answered = frames_sent == 0 or (folder/f'response_{frames_sent-1}.json').is_file()
                if ready and answered and frames_sent < GPU_READS:
                    p, yaw = read_pose(robot)
                    rgb, depth = read_rgb(sensor), read_depth(sensor)
                    if rgb is None:
                        continue
                    np.savez(folder/f'request_{frames_sent}.npz', rgb=rgb, depth=depth)
                    meta = {'position':p.tolist(), 'yaw':yaw, 'footprint':footprint,
                            'calibration':depth_calibration(stage, camera), 'sim_s':SimulationManager.get_simulation_time()}
                    write_atomic(folder/f'request_{frames_sent}.json', json.dumps(meta))
                    frames_sent += 1
            report['worker_timed_out'] = child.poll() is None
            end, _ = read_pose(robot)
            responses = [json.loads(f.read_text(encoding='utf-8')) for f in
                         (folder/f'response_{i}.json' for i in range(GPU_READS)) if f.is_file()]
            reads = [r for response in responses for r in response['reads']]
            frame_times = [r['frame_s'] for r in responses]
            done = folder/'done.json'
            report.update(complete=True, worker_exit_code=child.poll(), frames_answered=len(responses),
                load_s=(json.loads((folder/'ready.json').read_text(encoding='utf-8'))['load_s']
                        if (folder/'ready.json').is_file() else None),
                worker_peak_reserved_mib=(json.loads(done.read_text(encoding='utf-8'))['peak_reserved_mib']
                                          if done.is_file() else None),
                candidate_reads=len(reads), unreadable=sum(r['objects'] is None for r in reads),
                timeouts=sum(r['raw'] == 'TIMEOUT' for r in reads),
                first_frame_s=frame_times[0] if frame_times else None,
                later_frame_median_s=float(np.median(frame_times[1:])) if len(frame_times) > 1 else None,
                later_frame_max_s=max(frame_times[1:], default=None),
                shared={'gpu_used_peak_mib':max(samples, default=None),
                        'step_median_s':float(np.median(shared)) if shared else None,
                        'step_max_s':max(shared, default=None), 'steps':len(shared),
                        'sim_s_advanced':SimulationManager.get_simulation_time()-sim_began,
                        'wall_s':perf_counter()-began},
                robot_drift_m=float(np.linalg.norm(end[:2]-start[:2])), max_wheel_command_rad_s=wheel_max,
                readings=[[r['objects'] for r in response['reads']] for response in responses])
            report['passed'] = (report['worker_exit_code'] == 0 and len(responses) == GPU_READS
                                and report['timeouts'] == 0 and report['robot_drift_m'] <= .001 and wheel_max == 0)
        except Exception as exc:
            report.update(error=str(exc), traceback=traceback.format_exc())
        finally:
            stop_sampling.set()
            if child is not None and child.poll() is None:
                child.kill()  # Our own worker only.
            if log is not None:
                log.close()
            (folder/'gpu_share.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print('GPU SHARE RESULT: '+json.dumps({k:v for k, v in report.items() if k != 'readings'}), flush=True)
            print(f'GPU SHARE COMPLETE: {folder}', flush=True)

    def open_live():
        """Live mode: one folder holds reads, events and drive records."""
        nonlocal reader, session, beat_stop
        session = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_live_read')
        session.mkdir(parents=True)
        reader = LiveReader(session)
        reader.report['variant'] = variant
        beat_stop = threading.Event()

        def sample():
            while not beat_stop.wait(.5):
                (session/'heartbeat').write_text(str(perf_counter()), encoding='utf-8')
                if pending['busy']:
                    continue  # No extra process launches while driving.
                used = gpu_used_mib()
                if used is not None:
                    samples.append(used)
                    reader.report['gpu_used_peak_mib'] = max(samples)

        reader.start()
        threading.Thread(target=sample, daemon=True).start()
        status.text = 'Loading the 2B model...'
        detail.text = f'Layout seed {seed}. Results: {session.name}'

    def live_tick():
        """Never blocks on the model: send the latest request, take an answer if there is one."""
        nonlocal snapshot, job, no_job
        if pending['stop']:
            pending.update(stop=False, request=None)
            record_ui({'event':'stop', 'status':'DONE'})
            status.text = 'STOP: approval cancelled. The robot is not moving.'
            detail.text = 'Select a request again before Start.'
        state = reader.check_worker()
        if state == 'ready':
            status.text = 'READY. Press a request to read the current frame.'
        elif state == 'ended':
            status.text = 'HOLD: 2B process ended. See worker.log'
            detail.text = 'No motion is possible. Press Quit.'
        reader.report['max_wheel_command_while_reading_rad_s'] = max(
            reader.report['max_wheel_command_while_reading_rad_s'], float(np.max(np.abs(drive._targets[0]))))
        if pending['request'] is not None:
            text, pending['request'] = pending['request'], None
            job = None
            if reader.dead:
                status.text = 'HOLD: 2B process ended. See worker.log'
            elif not reader.ready:
                status.text = 'Still loading the 2B model. Press again in a moment.'
            elif snapshot.get('used'):
                detail.text = 'This view is after a run. Press Reset scene or New layout first.'
                record_ui({'event':'request', 'status':'IGNORED', 'reason':'view_after_run', 'request':text})
            else:
                reader.request(text)
                record_ui({'event':'request', 'status':'QUEUED', 'request':text})
                status.text = f'SELECTING: {text} | not approved yet'
                detail.text = 'Waiting for the 2B answer. Start is not available.'
        if reader.has_work():
            frame = capture()
            if reader.has_work():  # STOP or a new request may have arrived during the capture.
                text = reader.send(frame, SimulationManager.get_simulation_time(), perf_counter())
                panel.set_image(frame['rgb'])
                status.text = f'SELECTING: {text} (2B is reading) | not approved'
        answer = reader.poll(perf_counter())
        if answer is None:
            return
        row, selection, frame = answer
        reader.report['idle_step_max_s'] = max(idle_steps, default=None)
        if row['status'] == 'TIMEOUT':
            status.text = f"HOLD: TIMEOUT | {row['request']} | not approved"
            return
        if selection is None:
            return  # Cancelled meanwhile: nothing of this answer is shown or used.
        snapshot = frame
        marked = marks(selection)
        panel.set_image(marked)
        Image.fromarray(marked).save(session/f"read_{row['index']:02d}.png")
        read_as = ', '.join('+'.join(' '.join(o) for o in (r['objects'] or [['unreadable', '']]))
                            for r in row['readings'])
        if row['approved']:
            job = reader.approved['selection']
            x, y = job['goal_world_xy_m']
            status.text = f'APPROVED: {" ".join(job["read_as"][0])} | {row["request"]} | {row["answer_s"]:.1f}s'
            detail.text = f'2B: {read_as}. Goal x {x:.3f} m, y {y:.3f} m. Check the box, then Start.'
            reader.publish()
        else:
            job = None
            held = 'MEASURE' if selection['status'] == 'ACCEPTED' else f"HOLD: {selection['reason']}"
            status.text = f'{held} | {row["request"]} | {row["answer_s"]:.1f}s | not approved'
            detail.text = f'2B: {read_as}. No motion.'

    def detour_step(outcome):
        """After one leg of a detour: choose the next one from a fresh stationary frame."""
        nonlocal snapshot, job, scene_items
        record = reader.report['detours'][-1]
        step = detour.after_run(outcome)
        record['legs'].append({'phase':detour.phase, 'outcome':outcome})
        if step == 'done':
            text = 'ARRIVED' if detour.phase == 'final' else 'ARRIVED (no detour needed)'
            finish_detour('ARRIVED')
            status.text = f'{text} | PASS'
            return
        if step == 'hold':
            reason = f'{detour.phase}_{outcome}'
            finish_detour(f'HOLD_{reason}')
            status.text = f'HOLD: detour stopped ({reason}). The robot is not moving.'
            return
        if variant == 'waypoint' and step == 'turn':  # The way past the waypoint closes now.
            added = waypoint_obstacle(read_pose(robot)[0], detour.goal)
            add_objects([added], '/World/DetourObstacle', collide=False)
            scene_items = scene_items+[added]
            record['added_obstacle'] = added
        snapshot = capture()
        panel.set_image(snapshot['rgb'])
        if detour is None:  # STOP, Reset or a request arrived while the frame was taken.
            return
        remember(snapshot)
        if step == 'bypass':
            meta = snapshot['meta']
            report = bypass_candidates(snapshot['depth'], meta['calibration'], (meta['position'], meta['yaw']),
                                       meta['footprint'], detour.goal)
            job = detour.waypoint_leg(report)
            record['bypass'] = report
            sides = ', '.join(f"{n} {report[n]['status']}" for n in ('left', 'right'))
            if job is None:
                finish_detour('HOLD_no_passable_side')
                status.text = f'HOLD: no passable side ({sides}). The robot is not moving.'
                return
            record['waypoint_world_xy_m'] = detour.waypoint
            status.text = f"DETOUR {job['side']} | {sides}"
        elif step == 'turn':
            job = detour.turn_leg()
            status.text = 'DETOUR: turning to look at the target again'
        else:  # Read again from here; the approach stays off until this exact object is approved.
            detour.phase = 'reread'
            reader.allow_blocked = False  # The second leg must be observed clear.
            reader.request(detour.request)
            job = None
            status.text = f'DETOUR: reading again | {detour.request} | not approved'
            return
        pending['target'] = 'click'

    def remember(frame):
        meta = frame['meta']
        detour.memory.add(frame['depth'], meta['calibration'], (meta['position'], meta['yaw']), meta['footprint'])

    def detour_reread():
        """The reread answered: drive the last leg only for the same object with a clear way."""
        nonlocal job
        if reader.flight is not None or reader.next is not None:
            return
        record = reader.report['detours'][-1]
        token = reader.start_token()
        if token is None or not detour.same_target(reader.approved['selection']):
            reason = reader.why if token is None else 'different_target'
            record['reread'] = reason
            job = None
            reader.cancel(reason)
            finish_detour(f'HOLD_reread_{reason}')
            status.text = f'HOLD: target not confirmed ({reason}). Select again, then Start.'
            return
        record['reread'] = 'same_target'
        detour.phase = 'final'
        job = reader.approved['selection']
        record['final_goal_world_xy_m'] = job['goal_world_xy_m']
        pending.update(target='click', token=token)

    def show_snapshot(message):
        panel.set_image(snapshot['rgb'])
        if live:
            status.text = f'Layout seed {seed}. '+('READY.' if reader is not None and reader.ready else 'Loading the 2B model...')
            detail.text = 'Pick a request. 2B reads the current frame; nothing moves before Start.'
            return
        status.text = (f'Demo seed {seed}. ' if demo is True else f'Demo scene {demo}. ' if demo else f'Random layout seed {seed}. ')+message
        detail.text = ('Pick a request. Colors and shapes were read earlier by the VLM (saved reading).'
                       if demo else 'Click an object or the floor.')

    try:
        if not gpu_share:
            enable_extension('omni.kit.livestream.app')
        enable_extension('isaacsim.sensors.experimental.rtx')
        print('[APPROACH UI] waiting for scene initialization', flush=True)
        robot, stage, camera, sensor, footprint = setup()
        if gpu_share:
            share_gpu()
            return
        print('[APPROACH UI] scene initialized; constructing panel', flush=True)
        if live:
            presets_live = COLOR_PRESETS if variant == 'colors' else LIVE_PRESETS
            panel = ApproachPanel(choose, stop, clicked, reset, requested, presets_live, new_layout=True,
                                  quit=quit_app)
        elif demo:
            panel = ApproachPanel(choose, stop, clicked, reset, requested, presets)
        else:
            panel = ApproachPanel(choose, stop, clicked, reset) if click_mode else ApproachPanel(choose, stop)
        status, detail = panel.status, panel.detail
        status.text = 'Ready. Select a target to start. Each run resets the scene.'
        if click_mode:
            snapshot = capture()
            show_snapshot('Ready.')
        app.update()
        panel.show()  # Reassert position/visibility after the first UI layout update.
        app.update()
        panel.log_state('ready_after_layout')
        if live:
            panel.set_image(snapshot['rgb'])
            open_live()
        if capture_scenes:
            # Stationary frames for offline evaluation; no lease is ever granted, so nothing drives.
            suffix = {'recognition':'_recognition_scenes', 'holdout':'_holdout_scenes'}.get(capture_scenes[0]['type'],
                                                                                          '_eval_scenes')
            folder = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+suffix)
            folder.mkdir(parents=True)
            saved = []
            for scene in capture_scenes:
                scene_items = scene['items']
                robot, stage, camera, sensor, footprint = setup()
                frame = capture()
                Image.fromarray(frame['rgb']).save(folder/f"{scene['name']}.png")
                np.save(folder/f"{scene['name']}_depth.npy", frame['depth'], allow_pickle=False)
                saved.append({**scene, 'meta':frame['meta']})
                (folder/'scenes.json').write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f"SCENE CAPTURED {len(saved)}/{len(capture_scenes)}: {scene['name']}", flush=True)
            print(f'SCENE CAPTURE COMPLETE: {folder}', flush=True)
            return
        while app.is_running() and not app.is_exiting() and not pending['quit']:
            if suite is not None and pending['target'] is None:
                if pending['stop'] and queue:  # A real STOP ends the suite; nothing restarts.
                    queue.clear(); aborted = True
                if not queue:
                    break
                next_target, scenario = queue.pop(0)
                if next_target == 'click':
                    fault = None
                    seed, case = scenario
                    scene_items = random_layout(seed)
                    robot, stage, camera, sensor, footprint = setup()
                    snapshot = capture()
                    if pending['stop']:  # STOP pressed while the scene was being rebuilt.
                        queue.clear(); aborted = True
                        continue
                    pixel = auto_pixel(case, scene_items, snapshot['depth'], snapshot['meta'], variant=seed-1)
                    selection = None if pixel is None else select_click(snapshot['depth'], snapshot['meta'], pixel)
                    panel.set_image(snapshot['rgb'] if selection is None else marks(selection))
                    refusal_case = case.startswith('refuse_')
                    if selection is None or selection['status'] != 'ACCEPTED' or refusal_case:
                        # Nothing drives; a refusal case passes only when the click was refused.
                        record = {'target':case, 'seed':seed, 'case':case, 'complete':True, 'selection':selection,
                                  'outcome':'NO_PIXEL' if selection is None else selection['reason'] or 'ACCEPTED',
                                  'passed':refusal_case and selection is not None and selection['status'] == 'REFUSED'}
                        suite_results.append(record)
                        Image.fromarray(snapshot['rgb'] if selection is None else marks(selection)).save(
                            suite/f'seed{seed}_{case}.png')
                        print('APPROACH SELECTION: '+json.dumps(record), flush=True)
                        continue
                    job = {**selection, 'case':case}
                else:
                    fault = None if scenario is None else FaultScenario(scenario)
                choose(next_target)
            if click_mode and suite is None and pending['reset'] is not None:
                seed += 0 if demo else pending['reset']
                no_job = 'reset_after_selection'
                record_ui({'event':'reset', 'status':'DONE'})
                pending.update(reset=None, click=None, request=None, target=None, stop=False)
                scene_items, job = demo_items if demo else layout(seed), None
                robot, stage, camera, sensor, footprint = setup()
                snapshot = capture()
                # Input given while the scene was rebuilding referred to the old view.
                pending.update(click=None, request=None, target=None)
                show_snapshot('Ready.')
                continue
            if click_mode and suite is None and pending['click'] is not None:
                pixel, pending['click'] = pending['click'], None
                if snapshot is None or snapshot.get('used') or not timeline.is_playing():
                    detail.text = 'This view is after a run. Press Reset or New random layout first.'
                    record_ui({'event':'click', 'status':'IGNORED', 'reason':'view_after_run', 'pixel_uv':list(pixel)})
                    continue
                selection = select_click(snapshot['depth'], snapshot['meta'], pixel)
                job = selection if selection['status'] == 'ACCEPTED' else None
                marked = marks(selection)
                panel.set_image(marked)
                if job is None:
                    status.text = f"REFUSED: {selection['reason']} (pixel {selection['pixel_uv']})"
                    detail.text = 'No motion. Click somewhere else.'
                else:
                    x, y = job['goal_world_xy_m']
                    status.text = f"{job['kind'].upper()} selected | goal x {x:.3f} m, y {y:.3f} m"
                    detail.text = 'Yellow cross: click. Green square: goal. Press Start.'
                clicks += 1
                record_ui({'event':'click', 'click':clicks, **selection})
                Image.fromarray(marked).save(session/f'click_{clicks:02d}.png')
                if job is None:
                    no_job = f"last_click_{clicks}_refused_{selection['reason']}"
                else:
                    job['click'] = clicks
                continue
            if demo and pending['request'] is not None:
                text, pending['request'] = pending['request'], None
                pending['target'] = None  # A new request always needs its own Start.
                if snapshot is None or snapshot.get('used') or not timeline.is_playing():
                    detail.text = 'This view is after a run. Press Reset scene first.'
                    record_ui({'event':'request', 'status':'IGNORED', 'reason':'view_after_run', 'request':text})
                    continue
                status.text = f'SELECTING: {text}'
                selection = select_from_reading(snapshot['depth'], snapshot['meta'], reading['candidates'], text, snapshot['rgb'])
                job = selection if selection['status'] == 'ACCEPTED' else None
                marked = marks(selection)
                panel.set_image(marked)
                clicks += 1
                record_ui({'event':'request', 'click':clicks, **selection})
                Image.fromarray(marked).save(session/f'request_{clicks:02d}.png')
                if job is None:
                    no_job = f"last_request_{clicks}_held_{selection['reason']}"
                    status.text = f"HOLD: {selection['reason']} | {text}"
                    unknown = selection.get('unknown_words')
                    detail.text = (f"Unknown word(s): {', '.join(unknown)}. " if unknown else '')+'No motion. Choose another request.'
                else:
                    job['click'] = clicks
                    x, y = job['goal_world_xy_m']
                    color, shape = job['read_as'][0]
                    status.text = f"CONFIRM: {color} {shape} | goal x {x:.3f} m, y {y:.3f} m | {text}"
                    detail.text = 'White box: object. Green square: goal. Press Start to drive.'
                continue
            auto = job is not None and job.get('auto', False)  # A detour leg under the given approval.
            if live:
                if detour is None or detour.phase == 'reread':
                    reader.allow_blocked = variant in DETOUR_VARIANTS and detour is None
                live_tick()
                if detour is not None and detour.phase == 'reread':
                    detour_reread()
                if (pending['target'] == 'click' and not auto
                        and (not reader.can_start() or reader.approved['selection']['click'] != pending['token'])):
                    job, no_job = None, reader.why
            if (demo or live) and pending['target'] == 'click' and job is not None and not job.get('auto'):
                # Approval refers to what was on screen: check the request and a fresh frame again.
                fresh = capture()
                if pending['stop']:
                    pending.update(target=None, stop=False)
                    continue
                if live and not reader.can_start():  # Changed while the fresh frame was taken.
                    pending['target'], job, no_job = None, None, reader.why
                    continue
                rows = reader.approved['rows'] if live else reading['candidates']
                again = select_from_reading(fresh['depth'], fresh['meta'], rows, job['request'], fresh['rgb'],
                                            allow_blocked=live and variant in DETOUR_VARIANTS and detour is None)
                if panel.request_text() != job['request'] or not same_destination(job, again):
                    reason = ('request_text_changed' if panel.request_text() != job['request']
                              else again['reason'] or 'scene_or_target_changed')
                    cancel_approval(reason)
                    record_ui({'event':'start', 'status':'CANCELLED', 'reason':reason})
                    pending['target'], job, no_job = None, None, 'approval_cancelled'
                    status.text = f'HOLD: approval cancelled ({reason})'
                    detail.text = 'No motion. Select the request again.'
                    continue
                snapshot, job = fresh, {**again, 'click':job['click']}
                if live and variant in DETOUR_VARIANTS and detour is None:
                    detour = Detour(job)
                    reader.report['detours'].append({'request':detour.request, 'goal_world_xy_m':detour.goal,
                                                     'anchor_world_xyz_m':detour.anchor, 'legs':[]})
                    remember(fresh)
            if pending['target'] == 'click' and job is None:
                pending['target'] = None
                detail.text = ('No approved destination. Select a request and wait for APPROVED.' if demo or live
                               else 'No accepted destination yet. Click an object or the floor first.')
                record_ui({'event':'start', 'status':'IGNORED', 'reason':no_job})
            if pending['target'] is None:
                lease.stop(); drive.stop()
                # A user timeline stop must not access the invalidated articulation.
                if timeline.is_playing():
                    mark = perf_counter()
                    advance()
                    if live:
                        (reader.flight['steps'] if reader.flight else idle_steps).append(perf_counter()-mark)
                else:
                    app.update()
                continue
            key = pending['target']
            pending.update(target=None, busy=True)
            if live:
                reader.cancel('destination_already_used')
            output = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_approach')
            output.mkdir(parents=True)
            clicked_job = job if key == 'click' else None
            if clicked_job is None:
                row, anchor = selections[key]
                request = REQUESTS[key]
            else:
                row, job = None, None
                no_job = 'destination_already_used'
                anchor = clicked_job['anchor_world_xyz_m']  # None for a floor destination.
                anchor = None if anchor is None else np.asarray(anchor, dtype=float)
                request = clicked_job['request'] if demo or live else f"click {clicked_job['kind']}"
            if clicked_job is not None and suite is None:
                record_ui({'event':'start', 'status':'STARTED', 'click':clicked_job['click'], 'folder':output.name})
            trace = []
            outcome = 'CYCLE_LIMIT'
            goal = None if clicked_job is None else clicked_job['goal_world_xy_m']
            overlaps = 0
            min_clearance = None
            stale_count = 0
            moving = None  # motion_key of a CLEAR command carried into the next cycle.
            forward_starts = turn_starts = 0
            drive_sim_start = drive_wall_start = None
            frames = FrameGuard()
            obstacle = None  # Visual-only scenario box, also scored for overlap.
            start = None
            result = {'complete':False, 'passed':False, 'request':request, 'live_vlm':False,
                      'controller_version':'approach_v6_click_goal',
                      'selection_report':str(REPORT), 'selection_report_sha256':digest(REPORT),
                      'limits':'Fixed recreated scene; simulator pose; no intermediate obstacles; no rear camera or route planner.'}
            if clicked_job is not None:
                result.update(seed=seed, selection=clicked_job, selection_report=None, selection_report_sha256=None,
                    limits='Seeded box/cylinder placement; simulator pose; straight approach only; no rear camera or route planner.')
            if demo:
                result.update(selection_source='saved_vlm_reading', vlm_reading=str(reading_path),
                              vlm_reading_sha256=digest(reading_path))
            if live:
                result.update(selection_source='live_2b_reading', live_vlm=True, live_session=session.name,
                              read_index=clicked_job['click'])
            (output/'plan.json').write_text(json.dumps({**result, 'objects':scene_items, 'recorded_selection':row,
                'stop_scenario':None if fault is None else fault.name,
                'source_sha256':{str(p):digest(p) for p in (Path(__file__),Path(__file__).parents[1]/'sim'/'approach.py',
                    Path(__file__).parents[1]/'sim'/'navigation.py',
                    Path(__file__).parent/'depth.py',Path(__file__).parent/'research_cases.py',
                    Path(__file__).parents[1]/'vlm'/'target.py')},
                'turn_speed_min_rad_s':.8,'turn_speed_max_rad_s':1.2,'turn_pulse_sim_s':PULSE_LEASE_S,
                'cruise_wheel_rad_s':CRUISE_WHEEL_RAD_S,'final_wheel_rad_s':FINAL_WHEEL_RAD_S,
                'slowdown_distance_m':SLOWDOWN_DISTANCE_M,'pulse_steps':PULSE_STEPS,'pulse_lease_sim_s':PULSE_LEASE_S,
                'stand_off_m':.30, 'goal_tolerance_m':GOAL_TOLERANCE_M, 'max_cycles':240, 'max_wall_s':360}, ensure_ascii=False, indent=2), encoding='utf-8')
            try:
                # A clicked destination belongs to the scene already on screen; do not rebuild it.
                if clicked_job is None:
                    robot, stage, camera, sensor, footprint = setup()
                else:
                    snapshot['used'] = True
                start, _ = read_pose(robot)
                # Records whether the SDK offers a frame id or capture time.
                info = sensor.get_data('distance_to_image_plane')[1]
                result['depth_frame_info'] = {k:str(v)[:80] for k,v in info.items()}
                Image.fromarray(read_rgb(sensor)).save(output/'start.png')
                started = perf_counter()
                drive_sim_start, drive_wall_start = SimulationManager.get_simulation_time(), started
                # Ground-truth geometry below is evaluation/abort only, never target steering.
                def monitor():
                    nonlocal overlaps, min_clearance
                    p, y = read_pose(robot)
                    d = min(clearance(robot_polygon(p,y,footprint), polygon(o))
                            for o in scene_items+([] if obstacle is None else [obstacle]))
                    min_clearance = d if min_clearance is None else min(min_clearance,d)
                    overlaps += int(d <= 0)

                for cycle in range(240):
                    settle = 0.
                    if moving is None:
                        mark = perf_counter()
                        lease.stop(); drive.stop(); advance(6); monitor()
                        settle = perf_counter()-mark
                    carried, moving = moving, None  # Every path below must re-earn motion.
                    continued = carried is not None
                    if pending['stop']:
                        outcome = 'USER_STOP'; break
                    if overlaps:
                        outcome = 'OVERLAP_STOP'; break
                    if perf_counter()-started > 360:
                        outcome = 'TIME_LIMIT'; break
                    p, yaw = read_pose(robot)
                    received = perf_counter()
                    depth = read_depth(sensor)
                    calibration = depth_calibration(stage, camera)
                    timing = {'settle':settle, 'depth_read':perf_counter()-received}
                    if fault is not None and fault.name in ('unknown','delay','duplicate'):
                        if fault.ready('FORWARD'):
                            fault.fire(SimulationManager.get_simulation_time(), p)
                        if fault.trigger is not None:  # The condition persists once injected.
                            if fault.name == 'unknown':  # Lose the floor, keep the target.
                                points, _ = unproject(depth, calibration)
                                depth = np.where(points[...,2] < .015, np.nan, depth).astype(np.float32)
                            elif fault.name == 'duplicate':
                                depth = frames.previous.copy()
                            else:
                                sleep(.3)
                    if not frames.accept(depth):
                        lease.stop(); drive.stop()
                        trace.append({'cycle':cycle,'action':'STOP_DUPLICATE_FRAME'})
                        stale_count += 1
                        if stale_count >= 8:
                            outcome = 'STALE_DECISION'; break
                        continue
                    meta = {'position':p.tolist(), 'yaw':yaw, 'footprint':footprint, 'calibration':calibration}
                    mark = perf_counter()
                    candidates, quality = proposals(depth, meta)
                    timing['proposals'] = perf_counter()-mark
                    selected = None if anchor is None else match_target(candidates, anchor)
                    if anchor is not None and selected is None:
                        outcome = 'TARGET_LOST_OR_AMBIGUOUS'; break
                    if goal is None:
                        loc = localize(selected, candidates, meta, .30)
                        if loc['goal_world_xy_m'] is None:
                            outcome = 'GOAL_CONFLICT'; break
                        goal = loc['goal_world_xy_m']
                        result['initial_localization'] = loc
                    action, left, right, distance = goal_command(p, yaw, goal)
                    # A floor destination has no target object, so no standoff rule applies.
                    clearance_now = observed_clearance(candidates if anchor is None else [selected], p, footprint)
                    if anchor is not None and clearance_now < .27:
                        outcome = 'STANDOFF_STOP'; break
                    mark = perf_counter()
                    gate = local_gate(depth, calibration, (p,yaw), footprint,
                                      horizon=min(.45,max(.15,distance+.04)))
                    timing['local_gate'] = perf_counter()-mark
                    if action == 'TURN':
                        # Circumscribed circle covers in-place swept body; rear remains unobserved.
                        turn_clearance = observed_clearance(candidates,p,footprint)
                        if (turn_clearance is None and anchor is not None) or (
                                turn_clearance is not None and turn_clearance < .12):
                            gate = {'decision':'UNKNOWN','reason':'turn_surface_too_close'}
                        if clicked_job is not None and clicked_job.get('auto') and detour is not None:
                            # A detour starts by turning away from what it stopped for, so the forward
                            # corridor may stay blocked. The whole turn circle decides instead; driving
                            # forward still needs a CLEAR corridor.
                            detour.memory.add(depth, calibration, (p, yaw), footprint)
                            circle = detour.memory.check(p, yaw, footprint)
                            if circle['status'] != 'CLEAR':
                                gate = {**gate, 'decision':circle['status'], 'reason':circle['reason']}
                            elif gate['reason'] == 'observed_corridor_obstacle':
                                gate = {**gate, 'decision':'CLEAR', 'reason':'turn_in_place_beside_observed_obstacle'}
                            gate = {**gate, 'turn_circle':circle}
                    age = perf_counter()-received
                    if age > .25:
                        lease.stop(); drive.stop()
                        stale_count += 1
                        trace.append({'cycle':cycle,'action':'STOP_STALE','depth_receipt_age_s':age})
                        if stale_count >= 8:
                            outcome = 'STALE_DECISION'; break
                        continue  # Remain stopped, acquire a new observation; never use the old one.
                    trace.append({'cycle':cycle,'position':p.tolist(),'yaw':yaw,'goal':goal,'action':action,
                        'requested_wheel_rad_s':[left,right], 'pulse_samples':[], 'continued':continued,
                        'goal_distance_m':distance,'target_observed_clearance_m':clearance_now,'gate':gate,
                        'depth_receipt_age_s':age,'candidate':None if selected is None else selected['id'],'quality':quality,'timing_s':timing})
                    gap_text = '-' if clearance_now is None else f'{clearance_now:.3f}m'
                    status.text = f'{"DRIVING" if demo or live else key}: {action} | goal {distance:.3f}m | surface gap {gap_text}'
                    detail.text = gate['decision']+' / '+gate['reason']
                    if clicked_job is not None and clicked_job.get('turn_only') and action != 'TURN':
                        outcome = 'ALIGNED'; break
                    if action == 'ARRIVED':
                        outcome = ('GOAL_REACHED' if anchor is None or clearance_now <= .40
                                   else 'GOAL_REACHED_GAP_MISMATCH')
                        break
                    if gate['decision'] != 'CLEAR':
                        outcome = gate['decision']+'_STOP'; break
                    # Do not spend the observation freshness budget on disk/PNG serialization.
                    if perf_counter()-received > .25:
                        lease.stop(); drive.stop()
                        stale_count += 1
                        trace[-1]['action'] = 'STOP_STALE'
                        if stale_count >= 8:
                            outcome = 'STALE_DECISION'; break
                        continue
                    stale_count = 0
                    key_now = motion_key(action, right)
                    if continued and key_now != carried:
                        continue  # Stop first; change motion only after a stationary observation.
                    forward_starts += int(action == 'FORWARD' and not continued)
                    turn_starts += int(action == 'TURN' and not continued)
                    if fault is not None and fault.name in STOP_OBSTACLES and distance <= .32 and fault.ready(action):
                        # Placed 18 cm ahead of the bumper; only the depth image can reveal it.
                        ahead = footprint['front']+.20
                        kind, size, color = STOP_OBSTACLES[fault.name]
                        obstacle = obj(p[0]+ahead*math.cos(yaw), p[1]+ahead*math.sin(yaw), kind=kind,
                                       yaw=math.degrees(yaw), size=size, color=color)
                        add_objects([obstacle], '/World/StopTestObstacle', collide=False)
                        fault.fire(SimulationManager.get_simulation_time(), p)
                    lease.allow(SimulationManager.get_simulation_time(),perf_counter(),duration=PULSE_LEASE_S)
                    if fault is not None and fault.name == 'lease_expiry' and fault.ready(action):
                        fault.fire(SimulationManager.get_simulation_time(), p)
                        sleep(.8)  # Longer than the lease's wall-clock limit.
                    interrupted = False
                    mark = perf_counter()
                    for step in range(PULSE_STEPS):
                        current, current_yaw = read_pose(robot)
                        if step == 2 and fault is not None and fault.name.startswith('stop_') and fault.ready(action):
                            fault.fire(SimulationManager.get_simulation_time(), current)
                            stop()  # Same callback as the UI STOP button.
                        a,l,r,_ = goal_command(current,current_yaw,goal)
                        if pending['stop'] or motion_key(a,r) != key_now or not lease.active(SimulationManager.get_simulation_time(),perf_counter()):
                            lease.stop(); drive.stop(); interrupted = True
                        else:
                            drive.set_wheel_velocities(l,r)
                        commanded = drive._targets[0].tolist()
                        if any(commanded):
                            frames.mark_motion()
                        advance(); monitor()
                        actual = robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0].tolist()
                        actual_p, actual_yaw = read_pose(robot)
                        trace[-1]['pulse_samples'].append({'sim_s':SimulationManager.get_simulation_time(),
                            'wall_s':perf_counter()-started,
                            'commanded_wheel_rad_s':commanded,'actual_wheel_rad_s':actual,
                            'yaw':actual_yaw,'position':actual_p.tolist(),
                            'lease_active':lease.active(SimulationManager.get_simulation_time(),perf_counter())})
                        if overlaps:
                            lease.stop(); drive.stop(); interrupted = True
                        if interrupted:
                            break
                    timing['pulse'] = perf_counter()-mark
                    if fault is not None:
                        fault.pulses[action] += 1
                    moving = None if interrupted else key_now
                    if moving is None:
                        lease.stop(); drive.stop()
                    mark = perf_counter()
                    if cycle%10 == 0:
                        (output/'trace.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
                        Image.fromarray(read_rgb(sensor)).save(output/f'front_{cycle:03d}.png')
                    timing['record'] = perf_counter()-mark
                    if cycle%10 == 0:
                        print(f'APPROACH {key}: cycle={cycle} action={action} yaw={math.degrees(yaw):.2f} distance={distance:.3f}',flush=True)
                lease.stop(); drive.stop()
                drive_sim_s = SimulationManager.get_simulation_time()-drive_sim_start
                drive_wall_s = perf_counter()-drive_wall_start
                # A stop can be decided while rolling. Measure braking first (bounded), then drift.
                brake_from, _ = read_pose(robot)
                brake_start = SimulationManager.get_simulation_time()
                for _ in range(6):
                    advance(); monitor()
                    if max(abs(v) for v in robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0]) <= .1:
                        break
                rest, _ = read_pose(robot)
                brake_sim_s = SimulationManager.get_simulation_time()-brake_start
                brake_distance = float(np.linalg.norm(rest[:2]-brake_from[:2]))
                rest_time = SimulationManager.get_simulation_time()
                advance(45); monitor()
                end, end_yaw = read_pose(robot)
                wheels = robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0].tolist()
                drift = float(np.linalg.norm(end[:2]-rest[:2]))
                stopped = drift <= .001 and max(abs(v) for v in wheels) <= .1
                error = None if goal is None else float(np.linalg.norm(end[:2]-np.asarray(goal)))
                # Identify the evaluated object from the recorded measured anchor, only for scoring.
                actual_gap = None
                if anchor is not None:
                    truth = min(scene_items,key=lambda o: np.linalg.norm(np.asarray(o['center'])[:2]-anchor[:2]))
                    actual_gap = clearance(robot_polygon(end,end_yaw,footprint),polygon(truth))
                passed = (outcome == 'GOAL_REACHED' and stopped and overlaps == 0 and error <= .035
                          and (actual_gap is None or .27 <= actual_gap <= .40))
                result.update(complete=True,passed=passed,outcome=outcome,start=start.tolist(),end=end.tolist(),
                    goal_world_xy_m=goal,final_goal_error_m=error,actual_target_clearance_m=actual_gap,
                    overlap_samples=overlaps,min_footprint_clearance_m=min_clearance,stopped_verified=stopped,
                    stop_drift_m=drift,brake_sim_s=brake_sim_s,brake_distance_m=brake_distance,stop_observation_sim_s=SimulationManager.get_simulation_time()-rest_time,
                    actual_wheel_rad_s=wheels,cycles=len(trace),
                    forward_starts_from_rest=forward_starts,turn_starts_from_rest=turn_starts,drive_sim_s=drive_sim_s,drive_wall_s=drive_wall_s)
                if fault is not None:
                    result.update(passed=fault.passed(outcome, stopped, overlaps), stop_test=fault.summary())
                Image.fromarray(read_rgb(sensor)).save(output/'end.png')
            except Exception as exc:
                lease.stop(); drive.stop()
                result.update(outcome='TIMELINE_STOP' if isinstance(exc,TimelineInterrupted) else 'ERROR',
                              error=str(exc),traceback=traceback.format_exc(),timeline_playing=timeline.is_playing())
                print(result['traceback'],flush=True)
            finally:
                lease.stop(); drive.stop(); pending['busy'] = False
                (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
                (output/'trace.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
                if suite is not None:
                    if fault is not None and fault.name.startswith('stop_') and fault.trigger is not None:
                        pending['stop'] = False  # The injected STOP belongs to this trial only.
                    suite_results.append({'target':key,'folder':str(output),
                        **({} if clicked_job is None else {'case':clicked_job.get('case')}),**result})
                    (suite/'results.json').write_text(json.dumps({'complete':False,'results':suite_results},ensure_ascii=False,indent=2),encoding='utf-8')
            if clicked_job is not None and suite is None:
                record_ui({'event':'run_end', 'click':clicked_job['click'], 'folder':output.name,
                           'outcome':result.get('outcome'), 'passed':result['passed']})
            # A leg inside a detour is not an arrival at the approved target.
            part = clicked_job is not None and (detour is not None or clicked_job.get('auto', False))
            if click_mode and suite is None and timeline.is_playing():
                snapshot = {**capture(), 'used':True}
                panel.set_image(snapshot['rgb'])
            status.text = f"{result['outcome']} | {'PASS' if result['passed'] else 'CHECK LOG'}"
            if live:
                pending.update(stop=False, request=None)  # Nothing queued during a run survives it.
                reader.report['runs'].append({'folder':output.name, 'read_index':clicked_job['click'],
                    'leg':clicked_job['kind'] if clicked_job.get('auto') else
                          detour.phase if detour is not None else 'approach', **{k:result.get(k) for k in ('outcome', 'passed', 'final_goal_error_m', 'overlap_samples',
                                                 'actual_target_clearance_m', 'stopped_verified')}})
                reader.save()
            if (demo or live) and result['passed']:
                status.text = f'ARRIVED | PASS | {request}'
            detail.text = str(output)+(' | Press Reset scene.' if demo or live else ' | Press Reset or New random layout.' if click_mode
                                       else ' | Choose a target to reset and retry.')
            if part and (clicked_job.get('auto') or result.get('outcome') != 'GOAL_REACHED'):
                leg = clicked_job['kind'] if clicked_job.get('auto') else 'approach'
                status.text = f"DETOUR: {leg} leg ended with {result.get('outcome')}"
                detail.text = 'The target is not reached yet. STOP cancels the detour.'
            print('APPROACH RESULT: '+json.dumps(result,ensure_ascii=True),flush=True)
            if detour is not None:
                detour_step(result.get('outcome'))
        if suite is not None:
            (suite/'results.json').write_text(json.dumps({'complete':not queue and not aborted,
                'passed':not queue and not aborted and all(r['passed'] for r in suite_results),'results':suite_results},ensure_ascii=False,indent=2),encoding='utf-8')
            print(f'APPROACH SUITE COMPLETE: {suite}',flush=True)
    finally:
        lease.stop()
        if drive is not None:
            drive.stop()
        if reader is not None:
            beat_stop.set()
            error = sys.exc_info()[1]
            reader.close(f'exception: {error}' if error else 'quit_button' if pending['quit'] else 'app_exit')
            reader.log('closing_simulation_app')
        if callback is not None:
            SimulationManager.deregister_callback(callback)
        if panel is not None:
            panel.close()
        app_utils.stop(); app.close()
