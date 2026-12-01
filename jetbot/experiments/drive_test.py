"""Runnable depth-to-wheel demo: track a straight line, pass a wide gate, stop at obstacles."""
import json
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
from jetbot.paths import COMPARISON_CAPTURES
from jetbot.sim.navigation import local_gate, CommandLease, straight_wheel_targets
from jetbot.experiments.research_cases import obj, polygon, robot_polygon, clearance


def cases():
    return [
        {"name":"open","label":"1/4 Open road","objects":[],"goal_m":.30,"expected":"GOAL_REACHED"},
        {"name":"wide_gate","label":"2/4 Wide gate (34 cm)","objects":[obj(.72,.35),obj(.72,-.35)],"goal_m":1.05,"expected":"GOAL_REACHED"},
        {"name":"narrow_gate","label":"3/4 Narrow gate (18 cm)","objects":[obj(.72,.27),obj(.72,-.27)],"goal_m":.30,"expected":"OBSTACLE_STOP"},
        {"name":"front_stop","label":"4/4 Obstacle ahead","objects":[obj(.72,0)],"goal_m":.30,"expected":"OBSTACLE_STOP"},
    ]


def main():
    from jetbot.sim.runtime import create_app
    _,app=create_app()
    from PIL import Image
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    import omni.ui as ui
    from jetbot.sim.scene import build_scene,app_utils,enable_extension,RenderingManager,SimulationManager,IsaacEvents
    from jetbot.sim.scene import ROBOT_PATH,ViewportManager
    from jetbot.sim.drive import JetbotDrive,read_pose
    from jetbot.sim.camera import make_front_camera,read_rgb,read_depth,depth_calibration
    from jetbot.experiments.depth import digest
    output=COMPARISON_CAPTURES/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_drive_test")
    output.mkdir(parents=True)
    plan={"cases":cases(),"base_wheel_rad_s":2.5,"pulse_sim_seconds":.2,"horizon_m":.45,
          "max_cycles":120,"max_case_wall_s":240,"blocked_confirmations":4,
          "stop_drift_tolerance_m":.001,"rest_wheel_tolerance_rad_s":.1,
          "uncertain_confirmations":8,"simulation_only":True,"vlm_connected":False,
          "limitations":["10cm near blind region", "receipt time, not capture timestamp", "simulator pose used for line tracking",
                          "geometric overlap observer, not a contact sensor", "straight-line only"],
          "source_sha256":{p.name:digest(p) for p in (Path(__file__),Path(__file__).parents[1]/"sim"/"navigation.py")}}
    (output/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    print(f"DRIVE TEST OUTPUT: {output}",flush=True)
    callback=None;drive=None;sensor=None;lease=CommandLease()
    report={"complete":False,"passed":False,"results":[]}
    window=None
    try:
        enable_extension("omni.kit.livestream.app")
        enable_extension("isaacsim.sensors.experimental.rtx")
        window=ui.Window("JetBot Driving Test",width=440,height=210)
        with window.frame:
            with ui.VStack(spacing=8):
                title=ui.Label("Preparing driving test...",height=28)
                state=ui.Label("STOP",height=26)
                progress=ui.Label("Depth checks + wheel control",height=26)
                detail=ui.Label("Straight line only. Stop with stop_remote.bat.",word_wrap=True)

        def advance(count):
            for _ in range(count):
                if not app.is_running() or app.is_exiting():
                    raise RuntimeError("Application closed")
                SimulationManager.step();RenderingManager.render();app.update()

        def apply_with_watchdog(dt,context):
            if not lease.active(SimulationManager.get_simulation_time(),perf_counter()):
                drive.stop()
            drive.apply_targets(dt,context)

        for case in plan["cases"]:
            if callback is not None:
                lease.stop();drive.stop()
                SimulationManager.deregister_callback(callback);callback=None
            app_utils.stop();sensor=None
            robot=build_scene();drive=JetbotDrive(robot)
            stage,camera_path,sensor=make_front_camera(include_depth=True)
            for i,item in enumerate(case["objects"]):
                shape=UsdGeom.Cube.Define(stage,f"/World/DriveObstacle_{i}")
                shape.CreateSizeAttr(1.)
                shape.AddTranslateOp().Set(Gf.Vec3d(*item["center"]))
                shape.AddScaleOp().Set(Gf.Vec3f(*item["size"]))
                shape.CreateDisplayColorAttr([Gf.Vec3f(.85,.25,.05) if i==0 else Gf.Vec3f(.05,.4,.85)])
                UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            ViewportManager.set_camera_view("/OmniverseKit_Persp",eye=[1.4,-1.7,1.2],target=[.5,0,.1])
            title.text=case["label"];state.text="STOP - preparing";progress.text="Settling robot and camera"
            lease.stop()
            app_utils.play()
            callback=SimulationManager.register_callback(apply_with_watchdog,IsaacEvents.POST_PHYSICS_STEP)
            advance(120)
            origin,origin_yaw=read_pose(robot)
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(ROBOT_PATH)).ComputeAlignedRange()
            footprint={"front":float(bounds.GetMax()[0]-origin[0]),"rear":float(bounds.GetMin()[0]-origin[0]),
                       "width":float(bounds.GetMax()[1]-bounds.GetMin()[1])}
            trace=[];blocked=0;uncertain=0;overlaps=0;min_clearance=None;max_lateral=0.;max_yaw=0.
            outcome="CYCLE_LIMIT";case_started=perf_counter()
            Image.fromarray(read_rgb(sensor)).save(output/(case["name"]+"_start.png"))

            def monitor():
                nonlocal overlaps,min_clearance,max_lateral,max_yaw
                p,y=read_pose(robot)
                _,_,track=straight_wheel_targets(p,y,origin,origin_yaw)
                max_lateral=max(max_lateral,abs(track["lateral_m"]))
                max_yaw=max(max_yaw,abs(track["heading_rad"]))
                robot_shape=robot_polygon(p,y,footprint)
                distances=[clearance(robot_shape,polygon(o)) for o in case["objects"]]
                if distances:
                    d=min(distances);min_clearance=d if min_clearance is None else min(d,min_clearance)
                    overlaps+=int(d<=0)
                return p,y

            for cycle in range(plan["max_cycles"]):
                lease.stop();drive.stop();advance(4)
                p,y=monitor()
                delta=p-origin
                traveled=float(delta[0]*math.cos(origin_yaw)+delta[1]*math.sin(origin_yaw))
                if traveled>=case["goal_m"]:
                    outcome="GOAL_REACHED";break
                if perf_counter()-case_started>plan["max_case_wall_s"]:
                    outcome="TIME_LIMIT";break
                received=perf_counter()
                try:
                    depth=read_depth(sensor)
                    gate=local_gate(depth,depth_calibration(stage,camera_path),(p,y),footprint,age_s=perf_counter()-received)
                except (ValueError,RuntimeError) as exc:
                    gate={"decision":"UNKNOWN","reason":"sensor_error","error":str(exc)}
                left,right,track=straight_wheel_targets(p,y,origin,origin_yaw)
                if not track["valid"]:
                    outcome="TRACKING_STOP";break
                if perf_counter()-received>.25:
                    gate={"decision":"UNKNOWN","reason":"decision_too_old"}
                blocked=blocked+1 if gate["decision"]=="BLOCKED" else 0
                uncertain=uncertain+1 if gate["decision"]=="UNKNOWN" else 0
                state.text=gate["decision"]+" - "+("MOVING" if gate["decision"]=="CLEAR" else "STOP")
                progress.text=f"Distance {traveled:.2f} / {case['goal_m']:.2f} m | cycle {cycle+1}"
                detail.text=gate["reason"]
                pulse_start=SimulationManager.get_simulation_time()
                if gate["decision"]=="CLEAR":
                    lease.allow(pulse_start,perf_counter())
                last_command_age=None
                commands=[]
                for _ in range(12):
                    now=SimulationManager.get_simulation_time()
                    current,current_yaw=read_pose(robot)
                    left,right,track=straight_wheel_targets(current,current_yaw,origin,origin_yaw)
                    if lease.active(now,perf_counter()) and track["valid"]:
                        drive.set_wheel_velocities(left,right)
                        commands.append([left,right]);last_command_age=now-pulse_start
                    else:
                        lease.stop();drive.stop()
                    advance(1);monitor()
                    if overlaps:
                        lease.stop();drive.stop();break
                lease.stop();drive.stop();advance(4)
                p,y=monitor()
                trace.append({"cycle":cycle,"gate":gate,"position":p.tolist(),"yaw":y,
                              "wheel_commands":commands,"last_active_command_age_sim_s":last_command_age})
                (output/(case["name"]+"_trace.json")).write_text(json.dumps(trace,indent=2),encoding="utf-8")
                if cycle%10==0:
                    print(f"DRIVE {case['name']}: cycle={cycle} x={p[0]:.3f} y={p[1]:.4f} gate={gate['decision']}",flush=True)
                if overlaps:
                    outcome="OVERLAP_STOP";break
                if blocked>=plan["blocked_confirmations"]:
                    outcome="OBSTACLE_STOP";break
                if uncertain>=plan["uncertain_confirmations"]:
                    outcome="UNCERTAIN_STOP";break
            lease.stop();drive.stop()
            rest_start,rest_yaw=read_pose(robot)
            rest_time_start=SimulationManager.get_simulation_time()
            advance(45)
            end,end_yaw=monitor()
            rest_drift=float(np.linalg.norm(end[:2]-rest_start[:2]))
            wheels=robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0].tolist()
            gate_cleared=None
            if case["name"]=="wide_gate":
                gate_cleared=bool(robot_polygon(end,end_yaw,footprint)[:,0].min()>.90)
            stopped=rest_drift<=plan["stop_drift_tolerance_m"] and max(abs(v) for v in wheels)<=plan["rest_wheel_tolerance_rad_s"]
            passed=outcome==case["expected"] and overlaps==0 and stopped and gate_cleared is not False
            result={"name":case["name"],"outcome":outcome,"expected":case["expected"],"passed":passed,
                    "start":origin.tolist(),"end":end.tolist(),"forward_m":float(end[0]-origin[0]),
                    "max_lateral_error_m":max_lateral,"max_yaw_error_deg":math.degrees(max_yaw),
                    "min_footprint_clearance_m":min_clearance,"overlap_samples":overlaps,
                    "wide_gate_fully_cleared":gate_cleared,"final_actual_wheel_rad_s":wheels,"cycles":len(trace)}
            result.update(stopped_verified=stopped,stop_drift_m=rest_drift,
                          stop_observation_sim_s=SimulationManager.get_simulation_time()-rest_time_start)
            report["results"].append(result)
            Image.fromarray(read_rgb(sensor)).save(output/(case["name"]+"_end.png"))
            (output/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            state.text=outcome;detail.text="PASS" if passed else "CHECK RESULT LOG"
            print("DRIVE RESULT: "+json.dumps(result),flush=True)
            advance(90)
        report.update(complete=True,passed=all(r["passed"] for r in report["results"]))
        (output/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        (output/"complete.json").write_text(json.dumps({"passed":report["passed"],"scenes":len(report["results"])}),encoding="utf-8")
        title.text="Driving test finished";state.text="STOP - all wheels stopped"
        progress.text=f"Passed {sum(r['passed'] for r in report['results'])}/{len(report['results'])} scenes"
        detail.text="Review results.json. Close with stop_remote.bat."
        print(f"DRIVE TEST COMPLETE: {output} passed={report['passed']}",flush=True)
        # Keep WebRTC visible, parked, until the user closes the demo.
        while app.is_running() and not app.is_exiting():
            lease.stop();drive.stop();advance(1)
    finally:
        lease.stop()
        if drive is not None:
            drive.stop()
        if callback is not None:
            SimulationManager.deregister_callback(callback)
        app_utils.stop();sensor=None;window=None;app.close()


if __name__=="__main__":
    main()
