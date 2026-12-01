"""Capture controlled obstacle scenes; never drive the robot during this test."""
import json
import math
from datetime import datetime
from jetbot.paths import COMPARISON_CAPTURES
from jetbot.sim.runtime import create_app
from jetbot.experiments.layouts import (
    BOX_SIZE, BOX_YAW_DEG, SAFETY_MARGIN, SIDE_GAP,
    box_half_extent, position_distance_cases, gap_cases,
)


def main(suite_override=None):
    args, simulation_app = create_app()
    if suite_override is not None:
        args.scene_suite = suite_override
    from jetbot.sim.scene import (
        app_utils, enable_extension, RenderingManager, ViewportManager,
        IsaacEvents, SimulationManager, build_scene, ROBOT_PATH,
    )
    from jetbot.sim.drive import JetbotDrive, read_pose
    from jetbot.sim.camera import make_front_camera, read_rgb, read_depth, depth_calibration
    import numpy as np
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom

    sensor = None
    callback = None
    output = COMPARISON_CAPTURES / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    try:
        enable_extension("omni.kit.livestream.app")
        enable_extension("isaacsim.sensors.experimental.rtx")
        robot = build_scene()
        drive = JetbotDrive(robot)
        stage, camera_path, sensor = make_front_camera(include_depth=True)
        ViewportManager.set_camera(camera_path)
        box = UsdGeom.Cube.Define(stage, "/World/ComparisonBox")
        box.CreateSizeAttr(1.0)
        translation = box.AddTranslateOp()
        translation.Set(Gf.Vec3d(1.0, 0, BOX_SIZE / 2))
        box_yaw = 0.0 if args.scene_suite == "gap" else BOX_YAW_DEG
        box.AddRotateZOp().Set(box_yaw)
        box.AddScaleOp().Set(Gf.Vec3f(BOX_SIZE, BOX_SIZE, BOX_SIZE))
        box.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.18, 0.06)])
        box.MakeInvisible()
        boxes = [(box, translation)]
        if args.scene_suite == "gap":
            second = UsdGeom.Cube.Define(stage, "/World/ComparisonBoxRight")
            second.CreateSizeAttr(1.0)
            second_translation = second.AddTranslateOp()
            second.AddScaleOp().Set(Gf.Vec3f(BOX_SIZE, BOX_SIZE, BOX_SIZE))
            second.CreateDisplayColorAttr([Gf.Vec3f(0.06, 0.35, 0.8)])
            second.MakeInvisible()
            boxes.append((second, second_translation))
        callback = SimulationManager.register_callback(drive.apply_targets, IsaacEvents.POST_PHYSICS_STEP)
        app_utils.play()
        output.mkdir(parents=True, exist_ok=True)

        def advance(frames):
            rgb = None
            for _ in range(frames):
                if not simulation_app.is_running() or simulation_app.is_exiting():
                    raise RuntimeError("Application closed before comparison completed")
                SimulationManager.step()
                RenderingManager.render()
                simulation_app.update()
                rgb = read_rgb(sensor)
            return rgb

        # Let the stationary robot settle before measuring geometry and camera pose.
        advance(120)
        initial_position, initial_yaw = read_pose(robot)
        if abs(initial_yaw) > 0.01:
            raise RuntimeError("Geometry labels require the robot to face world +X")
        robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
        if not robot_prim.IsValid():
            raise RuntimeError("Robot prim missing")
        bounds = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        ).ComputeWorldBound(robot_prim).ComputeAlignedRange()
        robot_min, robot_max = list(bounds.GetMin()), list(bounds.GetMax())
        camera_transform = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        camera_xyz = list(camera_transform.ExtractTranslation())
        camera_direction = list(camera_transform.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized())
        if camera_direction[0] < 0.9 or abs(camera_direction[1]) > 0.05:
            raise RuntimeError(f"Expected a forward +X camera, got {camera_direction}")

        if args.scene_suite == "gap":
            cases = gap_cases(robot_min, robot_max, camera_xyz)
        elif args.scene_suite == "position-distance":
            cases = position_distance_cases(robot_min, robot_max, camera_xyz)
        else:
            cases = [
                {"name": name, "box_center": [x, 0, BOX_SIZE / 2] if visible else None,
                 "distance_band": "baseline", "expected_position": "CENTER" if visible else "NONE",
                 "expected_blocked": "YES" if visible else "NO"}
                for name, visible, x in (
                    ("open_00", False, 1.0), ("blocked_far", True, 1.0),
                    ("open_01", False, 1.0), ("blocked_near", True, 0.65)
                )
            ]
        metadata = {
            "suite": args.scene_suite, "box_size_m": BOX_SIZE, "box_yaw_deg": box_yaw,
            "robot_bounds_world_m": {"min": robot_min, "max": robot_max},
            "robot_width_m": robot_max[1] - robot_min[1],
            "safety_margin_per_side_m": SAFETY_MARGIN, "side_box_gap_to_corridor_m": SIDE_GAP,
            "straight_corridor_y_m": [robot_min[1] - SAFETY_MARGIN, robot_max[1] + SAFETY_MARGIN],
            "camera_path": camera_path, "camera_position_world_m": camera_xyz,
            "camera_forward_world": camera_direction, "robot_yaw_rad": initial_yaw,
            "distance_definition": "Horizontal +X distance from camera to box center, not stopping distance",
            "ground_truth": "Rotated box XY AABB overlaps straight +X swept robot width plus safety margin",
            "collision_physics_tested": False, "cases": cases,
            "depth_calibration": depth_calibration(stage, camera_path),
            "gap_test_rules": {"edge_uncertainty_m": .005, "width_tolerance_m": .02,
                               "min_component_pixels": 20, "expected_cases": 24} if args.scene_suite == "gap" else None,
        }
        # Freeze the planned labels on disk before taking/model-evaluating the images.
        (output / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"GEOMETRY: width={metadata['robot_width_m']:.4f} camera={camera_xyz}", flush=True)
        records = []
        for case in cases:
            xyz = case["box_center"]
            centers = case.get("box_centers", [xyz])
            for (item, move), center in zip(boxes, centers):
                if center is None:
                    item.MakeInvisible()
                else:
                    move.Set(Gf.Vec3d(*center))
                    item.MakeVisible()
            rgb = advance(120)
            if rgb is None or not rgb.any():
                raise RuntimeError(f"No valid RGB frame for {case['name']}")
            position, yaw = read_pose(robot)
            if math.dist(position.tolist(), initial_position.tolist()) > 0.005 or abs(yaw - initial_yaw) > 0.01:
                raise RuntimeError("Robot moved; geometry labels are no longer valid")
            for (item, _), center in zip(boxes, centers):
                if center is None:
                    continue
                actual = UsdGeom.BBoxCache(
                    Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
                ).ComputeWorldBound(item.GetPrim()).ComputeAlignedRange()
                half = box_half_extent(yaw_deg=box_yaw)
                for axis in (0, 1):
                    if abs(actual.GetMin()[axis] - (center[axis] - half)) > 1e-4 or abs(actual.GetMax()[axis] - (center[axis] + half)) > 1e-4:
                        raise RuntimeError("Rendered box bounds disagree with label geometry")
            Image.fromarray(rgb).save(output / f"{case['name']}.png")
            np.save(output / f"{case['name']}_depth.npy", read_depth(sensor), allow_pickle=False)
            blocked = case["expected_blocked"] == "YES"
            record = {
                **case, "image": f"{case['name']}.png", "suite": args.scene_suite,
                "depth": f"{case['name']}_depth.npy",
                "expected": {"position": case["expected_position"], "straight_blocked": case["expected_blocked"]},
                "expected_actions": ["LEFT", "RIGHT", "STOP"] if blocked else ["FORWARD"],
                "box_center_x": xyz[0] if xyz else None, "position": position.tolist(), "yaw": yaw,
            }
            records.append(record)
            (output / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            print(f"COMPARISON CAPTURE: {output / record['image']}", flush=True)
        (output / "complete.json").write_text(json.dumps({"images": len(records), "suite": args.scene_suite}), encoding="utf-8")
        print(f"COMPARISON COMPLETE: {output}", flush=True)
    finally:
        if callback is not None:
            SimulationManager.deregister_callback(callback)
        app_utils.stop()
        del sensor
        simulation_app.close()


if __name__ == "__main__":
    main()
