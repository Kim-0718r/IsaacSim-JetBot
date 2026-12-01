"""Advanced static scenes and bounded closed-loop simulation trials. No VLM actuation."""
import json
import math
from datetime import datetime
from time import perf_counter
from jetbot.paths import COMPARISON_CAPTURES
from jetbot.experiments.research_cases import static_cases, motion_cases, polygon, robot_polygon, clearance


def main(static_enabled=True, motion_subset=None):
    from jetbot.sim.runtime import create_app
    _, app = create_app()
    import numpy as np
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from jetbot.sim.scene import (build_scene, app_utils, enable_extension, RenderingManager,
                                 SimulationManager, IsaacEvents, ROBOT_PATH)
    from jetbot.sim.camera import make_front_camera, read_rgb, read_depth, depth_calibration
    from jetbot.sim.drive import JetbotDrive, read_pose
    from jetbot.sim.navigation import local_gate, CommandLease
    output=COMPARISON_CAPTURES/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_research")
    output.mkdir(parents=True)
    callback=None
    sensor=None
    drive=None
    chosen_motion=[case for case in motion_cases() if motion_subset is None or case["name"] in motion_subset]
    plan={"static":static_cases() if static_enabled else [], "motion":chosen_motion, "policy":{"pulse_seconds":.2,"wheel_rad_s":2.,
          "max_cycles":30,"near_horizon_m":.45,"max_receipt_age_s":.25,"wall_lease_s":.75},
          "limitations":["near blind prefix 10cm", "receipt time is not hardware capture timestamp",
                          "contact assessed by conservative 2D footprint overlap; no PhysX contact-event counter"]}
    plan["implementation_sha256"]={}
    from jetbot.experiments.depth import digest
    from pathlib import Path
    for source in (Path(__file__),Path(__file__).parents[1]/"sim"/"navigation.py"):
        plan["implementation_sha256"][source.name]=digest(source)
    (output/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    print(f"RESEARCH OUTPUT: {output}",flush=True)
    try:
        enable_extension("omni.kit.livestream.app")
        enable_extension("isaacsim.sensors.experimental.rtx")

        def setup():
            nonlocal callback,sensor,drive
            if callback is not None:
                SimulationManager.deregister_callback(callback)
                callback=None
            if drive is not None:
                drive.stop()
            app_utils.stop()
            sensor=None
            robot=build_scene()
            drive=JetbotDrive(robot)
            stage,path,sensor=make_front_camera(include_depth=True)
            app_utils.play()
            callback=SimulationManager.register_callback(drive.apply_targets,IsaacEvents.POST_PHYSICS_STEP)
            step(100)
            position,yaw=read_pose(robot)
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPrimAtPath(ROBOT_PATH)).ComputeAlignedRange()
            footprint={"front":float(bounds.GetMax()[0]-position[0]),"rear":float(bounds.GetMin()[0]-position[0]),
                       "width":float(bounds.GetMax()[1]-bounds.GetMin()[1])}
            return robot,stage,path,footprint

        def step(count):
            for _ in range(count):
                if not app.is_running() or app.is_exiting():
                    raise RuntimeError("Simulation closed before completion")
                SimulationManager.step()
                RenderingManager.render()
                app.update()

        def objects(stage,items,prefix):
            prims=[]
            for index,item in enumerate(items):
                path=f"/World/{prefix}_{index}"
                size=item["size"]
                if item["kind"]=="box":
                    shape=UsdGeom.Cube.Define(stage,path);shape.CreateSizeAttr(1.)
                    scale=size
                elif item["kind"]=="cylinder":
                    shape=UsdGeom.Cylinder.Define(stage,path);shape.CreateRadiusAttr(size[0]/2);shape.CreateHeightAttr(size[2]);shape.CreateAxisAttr("Z")
                    scale=[1,1,1]
                else:
                    shape=UsdGeom.Sphere.Define(stage,path);shape.CreateRadiusAttr(size[0]/2)
                    scale=[1,1,1]
                shape.AddTranslateOp().Set(Gf.Vec3d(*item["center"]))
                shape.AddRotateZOp().Set(item["yaw"])
                shape.AddScaleOp().Set(Gf.Vec3f(*scale))
                shape.CreateDisplayColorAttr([Gf.Vec3f(*item["color"])])
                UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
                prims.append(shape.GetPrim())
            return prims

        robot,stage,path,footprint=setup()
        position,yaw=read_pose(robot)
        static_meta={"footprint":footprint,"position":position.tolist(),"yaw":yaw,
                     "calibration":depth_calibration(stage,path)}
        (output/"static_geometry.json").write_text(json.dumps(static_meta,indent=2),encoding="utf-8")
        records=[]
        previous=[]
        for case in plan["static"]:
            for prim in previous:
                stage.RemovePrim(prim.GetPath())
            previous=objects(stage,case["objects"],"StaticObject")
            step(65)
            current,current_yaw=read_pose(robot)
            if np.linalg.norm(current-position)>.005 or abs(current_yaw-yaw)>.01:
                raise RuntimeError("Stationary robot drift invalidated geometry")
            Image.fromarray(read_rgb(sensor)).save(output/(case["name"]+".png"))
            np.save(output/(case["name"]+"_depth.npy"),read_depth(sensor),allow_pickle=False)
            records.append(case)
            (output/"static_manifest.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
            print(f"STATIC COMPLETE: {case['name']}",flush=True)
        (output/"static_complete.json").write_text(json.dumps({"images":len(records)}),encoding="utf-8")

        trials=[]
        for case in plan["motion"]:
            robot,stage,path,footprint=setup()
            objects(stage,case["objects"],"MotionObject")
            step(65)
            start,start_yaw=read_pose(robot)
            lease=CommandLease()
            steps=[]
            min_clearance=None
            overlap_steps=0
            def monitor():
                nonlocal min_clearance,overlap_steps
                p,y=read_pose(robot)
                shape=robot_polygon(p,y,footprint)
                distances=[clearance(shape,polygon(o)) for o in case["objects"]]
                if distances:
                    d=min(distances)
                    min_clearance=d if min_clearance is None else min(min_clearance,d)
                    overlap_steps+=int(d<=0)
                return p,y
            for cycle in range(plan["policy"]["max_cycles"]):
                drive.stop();lease.stop();step(8)
                pose=monitor()
                # Stamp actual receipt; a transport buffer fault is injected after cycle 5.
                acquired=perf_counter()
                depth=read_depth(sensor)
                calibration=depth_calibration(stage,path)
                injected=case.get("fault") if cycle>=5 else None
                if injected=="missing":
                    depth=None
                if injected=="stale":
                    acquired-=1.
                gate=local_gate(depth,calibration,pose,footprint,age_s=perf_counter()-acquired)
                before=pose[0].copy()
                command=gate["decision"]=="CLEAR"
                pulse_start=SimulationManager.get_simulation_time()
                if command:
                    lease.allow(pulse_start,perf_counter())
                active_frames=0
                last_command_time=None
                for frame in range(12):
                    now=SimulationManager.get_simulation_time()
                    if lease.active(now,perf_counter()):
                        drive.forward(2.);active_frames+=1
                        last_command_time=now
                    else:
                        drive.stop()
                    step(1)
                    monitor()
                drive.stop();lease.stop();step(8)
                after,after_yaw=monitor()
                row={"cycle":cycle,"gate":gate,"fault":injected,"commanded_forward":command,
                     "active_frames":active_frames,"position":after.tolist(),"yaw":after_yaw,
                     "last_active_command_age_sim_s":None if last_command_time is None else last_command_time-pulse_start,
                     "step_distance_m":float(np.linalg.norm(after[:2]-before[:2]))}
                steps.append(row)
                if cycle in (0,5,29):
                    Image.fromarray(read_rgb(sensor)).save(output/f"motion_{case['name']}_{cycle:02d}.png")
                if overlap_steps:
                    break
            end,end_yaw=read_pose(robot)
            trial={"name":case["name"],"start":start.tolist(),"end":end.tolist(),
                   "forward_displacement_m":float(end[0]-start[0]),"min_footprint_clearance_m":min_clearance,
                   "overlap_monitor_samples":overlap_steps,"cycles":steps,
                   "physical_colliders_enabled":True,"contact_event_sensor_used":False}
            trials.append(trial)
            (output/"motion_results.json").write_text(json.dumps(trials,indent=2),encoding="utf-8")
            print(f"MOTION COMPLETE: {case['name']} moved={trial['forward_displacement_m']:.4f} overlap={overlap_steps}",flush=True)
        (output/"complete.json").write_text(json.dumps({"static":len(records),"motion":len(trials)}),encoding="utf-8")
        print(f"RESEARCH COMPLETE: {output}",flush=True)
    finally:
        if drive is not None:
            drive.stop()
        if callback is not None:
            SimulationManager.deregister_callback(callback)
        app_utils.stop()
        sensor=None
        app.close()


if __name__=="__main__":
    main()
