"""Recreate chapter 21 scene and approach a recorded VLM-selected target. No live VLM."""
import json
import math
import traceback
from pathlib import Path
from datetime import datetime
from time import perf_counter
import numpy as np
from jetbot.paths import COMPARISON_CAPTURES
from jetbot.experiments.depth import digest
from jetbot.experiments.research_cases import polygon, robot_polygon, clearance
from jetbot.sim.navigation import CommandLease, local_gate
from jetbot.sim.approach import match_target, goal_command, observed_clearance
from jetbot.vlm.target import proposals, localize

CAPTURE = COMPARISON_CAPTURES/'20261129_175656_220050_research'
REPORT = CAPTURE/'20261129_184148_035021_targets'/'results.json'
REQUESTS = {'box': '주황색 상자로 가', 'cylinder': '파란 원기둥으로 가'}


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


class TimelineInterrupted(RuntimeError):
    pass


def main(auto_targets=()):
    # Validate saved selections before starting GPU simulation. Does not load torch/Qwen.
    selections = {key: load_selection(key) for key in REQUESTS}
    manifest = json.loads((CAPTURE/'static_manifest.json').read_text(encoding='utf-8'))
    items = next(c['objects'] for c in manifest if c['name'] == 'targets')
    from jetbot.sim.runtime import create_app
    _, app = create_app()
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from jetbot.sim.approach_ui import ApproachPanel
    from jetbot.sim.scene import (build_scene, app_utils, enable_extension, RenderingManager,
                                  SimulationManager, IsaacEvents, ROBOT_PATH, ViewportManager)
    from jetbot.sim.drive import JetbotDrive, read_pose
    from jetbot.sim.camera import make_front_camera, read_rgb, read_depth, depth_calibration
    import omni.timeline
    timeline = omni.timeline.get_timeline_interface()
    queue = list(auto_targets)
    suite = None
    suite_results = []
    if queue:
        suite = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_approach_suite')
        suite.mkdir(parents=True)
    lease = CommandLease()
    callback = None
    drive = None
    pending = {'target': None, 'stop': False, 'busy': False}
    panel = None  # Strong owner for window, widgets, menu and callbacks until shutdown.

    def choose(key):
        if not pending['busy']:
            pending.update(target=key, stop=False)

    def stop():
        pending['stop'] = True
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
        for i, item in enumerate(items):
            path = f'/World/ApproachTarget_{i}'
            if item['kind'] == 'box':
                shape = UsdGeom.Cube.Define(stage, path)
                shape.CreateSizeAttr(1.)
                scale = item['size']
            elif item['kind'] == 'cylinder':
                shape = UsdGeom.Cylinder.Define(stage, path)
                shape.CreateRadiusAttr(item['size'][0]/2)
                shape.CreateHeightAttr(item['size'][2]); shape.CreateAxisAttr('Z')
                scale = [1, 1, 1]
            else:
                raise ValueError('Only the fixed box/cylinder scene is supported')
            shape.AddTranslateOp().Set(Gf.Vec3d(*item['center']))
            shape.AddRotateZOp().Set(item['yaw'])
            shape.AddScaleOp().Set(Gf.Vec3f(*scale))
            shape.CreateDisplayColorAttr([Gf.Vec3f(*item['color'])])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        ViewportManager.set_camera_view('/OmniverseKit_Persp', eye=[1.6,-1.9,1.5], target=[.6,0,.1])
        app_utils.play()
        callback = SimulationManager.register_callback(watchdog, IsaacEvents.POST_PHYSICS_STEP)
        advance(120)
        p, y = read_pose(robot)
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(ROBOT_PATH)).ComputeAlignedRange()
        footprint = {'front':float(bounds.GetMax()[0]-p[0]), 'rear':float(bounds.GetMin()[0]-p[0]),
                     'width':float(bounds.GetMax()[1]-bounds.GetMin()[1])}
        return robot, stage, camera, sensor, footprint

    try:
        enable_extension('omni.kit.livestream.app')
        enable_extension('isaacsim.sensors.experimental.rtx')
        print('[APPROACH UI] waiting for scene initialization', flush=True)
        robot, stage, camera, sensor, footprint = setup()
        print('[APPROACH UI] scene initialized; constructing panel', flush=True)
        panel = ApproachPanel(choose, stop)
        status, detail = panel.status, panel.detail
        status.text = 'Ready. Select a target to start. Each run resets the scene.'
        app.update()
        panel.show()  # Reassert position/visibility after the first UI layout update.
        app.update()
        panel.log_state('ready_after_layout')
        while app.is_running() and not app.is_exiting():
            if suite is not None and pending['target'] is None:
                if not queue:
                    break
                choose(queue.pop(0))
            if pending['target'] is None:
                lease.stop(); drive.stop()
                # A user timeline stop must not access the invalidated articulation.
                if timeline.is_playing():
                    advance()
                else:
                    app.update()
                continue
            key = pending['target']
            pending.update(target=None, busy=True)
            output = COMPARISON_CAPTURES/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_approach')
            output.mkdir(parents=True)
            row, anchor = selections[key]
            trace = []
            outcome = 'CYCLE_LIMIT'
            goal = None
            overlaps = 0
            min_clearance = None
            stale_count = 0
            start = None
            result = {'complete':False, 'passed':False, 'request':REQUESTS[key], 'live_vlm':False,
                      'controller_version':'approach_v2_turn_floor',
                      'selection_report':str(REPORT), 'selection_report_sha256':digest(REPORT),
                      'limits':'Fixed recreated scene; simulator pose; no intermediate obstacles; no rear camera or route planner.'}
            (output/'plan.json').write_text(json.dumps({**result, 'objects':items, 'recorded_selection':row,
                'source_sha256':{str(p):digest(p) for p in (Path(__file__),Path(__file__).parents[1]/'sim'/'approach.py')},
                'turn_speed_min_rad_s':.8,'turn_speed_max_rad_s':1.2,'turn_pulse_sim_s':.2,
                'stand_off_m':.30, 'goal_tolerance_m':.025, 'max_cycles':240, 'max_wall_s':360}, ensure_ascii=False, indent=2), encoding='utf-8')
            try:
                robot, stage, camera, sensor, footprint = setup()
                start, _ = read_pose(robot)
                Image.fromarray(read_rgb(sensor)).save(output/'start.png')
                started = perf_counter()
                # Ground-truth geometry below is evaluation/abort only, never target steering.
                def monitor():
                    nonlocal overlaps, min_clearance
                    p, y = read_pose(robot)
                    d = min(clearance(robot_polygon(p,y,footprint), polygon(o)) for o in items)
                    min_clearance = d if min_clearance is None else min(min_clearance,d)
                    overlaps += int(d <= 0)

                for cycle in range(240):
                    lease.stop(); drive.stop(); advance(6); monitor()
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
                    meta = {'position':p.tolist(), 'yaw':yaw, 'footprint':footprint, 'calibration':calibration}
                    candidates, quality = proposals(depth, meta)
                    selected = match_target(candidates, anchor)
                    if selected is None:
                        outcome = 'TARGET_LOST_OR_AMBIGUOUS'; break
                    if goal is None:
                        loc = localize(selected, candidates, meta, .30)
                        if loc['goal_world_xy_m'] is None:
                            outcome = 'GOAL_CONFLICT'; break
                        goal = loc['goal_world_xy_m']
                        result['initial_localization'] = loc
                    action, left, right, distance = goal_command(p, yaw, goal)
                    clearance_now = observed_clearance([selected], p, footprint)
                    if clearance_now < .27:
                        outcome = 'STANDOFF_STOP'; break
                    gate = local_gate(depth, calibration, (p,yaw), footprint,
                                      horizon=min(.45,max(.15,distance+.04)))
                    if action == 'TURN':
                        # Circumscribed circle covers in-place swept body; rear remains unobserved.
                        turn_clearance = observed_clearance(candidates,p,footprint)
                        if turn_clearance is None or turn_clearance < .12:
                            gate = {'decision':'UNKNOWN','reason':'turn_surface_too_close'}
                    age = perf_counter()-received
                    if age > .25:
                        stale_count += 1
                        trace.append({'cycle':cycle,'action':'STOP_STALE','depth_receipt_age_s':age})
                        if stale_count >= 8:
                            outcome = 'STALE_DECISION'; break
                        continue  # Remain stopped, acquire a new observation; never use the old one.
                    trace.append({'cycle':cycle,'position':p.tolist(),'yaw':yaw,'goal':goal,'action':action,
                        'requested_wheel_rad_s':[left,right], 'pulse_samples':[],
                        'goal_distance_m':distance,'target_observed_clearance_m':clearance_now,'gate':gate,
                        'depth_receipt_age_s':age,'candidate':selected['id'],'quality':quality})
                    status.text = f'{key}: {action} | goal {distance:.3f}m | surface gap {clearance_now:.3f}m'
                    detail.text = gate['decision']+' / '+gate['reason']
                    if action == 'ARRIVED':
                        outcome = 'GOAL_REACHED' if clearance_now <= .40 else 'GOAL_REACHED_GAP_MISMATCH'
                        break
                    if gate['decision'] != 'CLEAR':
                        outcome = gate['decision']+'_STOP'; break
                    # Do not spend the observation freshness budget on disk/PNG serialization.
                    if perf_counter()-received > .25:
                        stale_count += 1
                        trace[-1]['action'] = 'STOP_STALE'
                        if stale_count >= 8:
                            outcome = 'STALE_DECISION'; break
                        continue
                    stale_count = 0
                    pulse = SimulationManager.get_simulation_time()
                    lease.allow(pulse,perf_counter(),duration=.20 if action=='TURN' else .10)
                    for _ in range(16 if action=='TURN' else 8):
                        current, current_yaw = read_pose(robot)
                        a,l,r,_ = goal_command(current,current_yaw,goal)
                        if pending['stop'] or a != action or not lease.active(SimulationManager.get_simulation_time(),perf_counter()):
                            lease.stop(); drive.stop()
                        else:
                            drive.set_wheel_velocities(l,r)
                        advance(); monitor()
                        actual = robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0].tolist()
                        actual_p, actual_yaw = read_pose(robot)
                        trace[-1]['pulse_samples'].append({'sim_s':SimulationManager.get_simulation_time(),
                            'actual_wheel_rad_s':actual,'yaw':actual_yaw,'position':actual_p.tolist(),
                            'lease_active':lease.active(SimulationManager.get_simulation_time(),perf_counter())})
                        if overlaps:
                            lease.stop(); drive.stop(); break
                    lease.stop(); drive.stop()
                    (output/'trace.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
                    if cycle%10 == 0:
                        Image.fromarray(read_rgb(sensor)).save(output/f'front_{cycle:03d}.png')
                    if cycle%10 == 0:
                        print(f'APPROACH {key}: cycle={cycle} action={action} yaw={math.degrees(yaw):.2f} distance={distance:.3f}',flush=True)
                lease.stop(); drive.stop()
                rest, _ = read_pose(robot)
                rest_time = SimulationManager.get_simulation_time()
                advance(45); monitor()
                end, end_yaw = read_pose(robot)
                wheels = robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0].tolist()
                drift = float(np.linalg.norm(end[:2]-rest[:2]))
                stopped = drift <= .001 and max(abs(v) for v in wheels) <= .1
                error = None if goal is None else float(np.linalg.norm(end[:2]-np.asarray(goal)))
                # Identify the evaluated object from the recorded measured anchor, only for scoring.
                truth = min(items,key=lambda o: np.linalg.norm(np.asarray(o['center'])[:2]-anchor[:2]))
                actual_gap = clearance(robot_polygon(end,end_yaw,footprint),polygon(truth))
                passed = outcome == 'GOAL_REACHED' and stopped and overlaps == 0 and error <= .035 and .27 <= actual_gap <= .40
                result.update(complete=True,passed=passed,outcome=outcome,start=start.tolist(),end=end.tolist(),
                    goal_world_xy_m=goal,final_goal_error_m=error,actual_target_clearance_m=actual_gap,
                    overlap_samples=overlaps,min_footprint_clearance_m=min_clearance,stopped_verified=stopped,
                    stop_drift_m=drift,stop_observation_sim_s=SimulationManager.get_simulation_time()-rest_time,
                    actual_wheel_rad_s=wheels,cycles=len(trace))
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
                    suite_results.append({'target':key,'folder':str(output),**result})
                    (suite/'results.json').write_text(json.dumps({'complete':False,'results':suite_results},ensure_ascii=False,indent=2),encoding='utf-8')
            status.text = f"{result['outcome']} | {'PASS' if result['passed'] else 'CHECK LOG'}"
            detail.text = str(output)+' | Choose a target to reset and retry.'
            print('APPROACH RESULT: '+json.dumps(result,ensure_ascii=True),flush=True)
        if suite is not None:
            (suite/'results.json').write_text(json.dumps({'complete':not queue,
                'passed':not queue and all(r['passed'] for r in suite_results),'results':suite_results},ensure_ascii=False,indent=2),encoding='utf-8')
            print(f'APPROACH SUITE COMPLETE: {suite}',flush=True)
    finally:
        lease.stop()
        if drive is not None:
            drive.stop()
        if callback is not None:
            SimulationManager.deregister_callback(callback)
        if panel is not None:
            panel.close()
        app_utils.stop(); app.close()
