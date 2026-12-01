"""Capture front RGB while repeating a predefined forward/backward sequence."""
from datetime import datetime
from jetbot.paths import CAMERA_CAPTURES
from jetbot.sim.runtime import create_app

CAPTURE_FRAMES = (0, 45, 90)
DRIVE_SPEED_RAD_S = 3.0
DRIVE_FRAMES = 120
PAUSE_FRAMES = 45

def main():
    args, simulation_app = create_app()
    from jetbot.sim.scene import (
        app_utils, enable_extension, RenderingManager, ViewportManager,
        IsaacEvents, SimulationManager, build_scene,
    )
    from jetbot.sim.drive import JetbotDrive, read_pose
    from jetbot.sim.camera import make_front_camera, read_rgb, add_visual_markers
    from PIL import Image
    from pxr import Usd, UsdGeom
    callback_id = None
    sensor = None
    try:
        enable_extension("omni.kit.livestream.app")
        enable_extension("isaacsim.sensors.experimental.rtx")
        robot = build_scene()
        drive = JetbotDrive(robot)
        stage, camera_path, sensor = make_front_camera()
        add_visual_markers(stage)
        ViewportManager.set_camera(camera_path)

        output = CAMERA_CAPTURES / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        callback_id = SimulationManager.register_callback(
            drive.apply_targets, IsaacEvents.POST_PHYSICS_STEP
        )
        app_utils.play()
        print(f"FRONT CAMERA READY: {camera_path} (repeating forward/backward demo)", flush=True)

        frame = 0
        first_capture = None
        capture_count = 0
        half_cycle_frames = DRIVE_FRAMES + PAUSE_FRAMES
        cycle_frames = 2 * half_cycle_frames
        drive_phases = {
            0: ("forward", lambda: drive.forward(DRIVE_SPEED_RAD_S)),
            DRIVE_FRAMES: ("stop", drive.stop),
            half_cycle_frames: ("backward", lambda: drive.backward(DRIVE_SPEED_RAD_S)),
            half_cycle_frames + DRIVE_FRAMES: ("stop", drive.stop),
        }
        while simulation_app.is_running() and not simulation_app.is_exiting():
            # Wait for a valid first image before moving so the first PNG is the baseline.
            if first_capture is not None:
                phase = drive_phases.get((frame - first_capture) % cycle_frames)
                if phase is not None:
                    name, command = phase
                    command()
                    position, _ = read_pose(robot)
                    print(f"CAMERA DRIVE: {name} chassis={position.tolist()}", flush=True)
            SimulationManager.step()
            RenderingManager.render()
            simulation_app.update()

            if capture_count < len(CAPTURE_FRAMES):
                if first_capture is None or frame - first_capture >= CAPTURE_FRAMES[capture_count]:
                    rgb = read_rgb(sensor)
                    if rgb is not None and rgb.any():
                        output.mkdir(parents=True, exist_ok=True)
                        destination = output / f"front_{capture_count:02d}.png"
                        Image.fromarray(rgb).save(destination)
                        pose = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path))
                        xyz = pose.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
                        # Render data comes from the camera; robot pose is a separate motion check.
                        pos, _ = read_pose(robot)
                        print(
                            f"FRONT RGB: {destination} shape={rgb.shape} dtype={rgb.dtype} "
                            f"chassis={pos.tolist()} camera_usd={tuple(xyz)}",
                            flush=True,
                        )
                        if first_capture is None:
                            first_capture = frame + 1
                        capture_count += 1
            if capture_count < len(CAPTURE_FRAMES) and frame >= 600:
                raise RuntimeError("Did not receive all three front RGB frames within 600 updates")
            frame += 1
            if args.test_frames > 0 and frame >= args.test_frames:
                break
    finally:
        try:
            if callback_id is not None:
                SimulationManager.deregister_callback(callback_id)
        finally:
            app_utils.stop()
            del sensor
            simulation_app.close()
