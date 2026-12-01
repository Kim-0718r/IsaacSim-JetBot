"""Predefined drive sequence, not VLM-controlled navigation."""
from jetbot.sim.runtime import create_app

DEMO_PHASES = (
    ("forward", 10.0, 120),
    ("stop", 0.0, 90),
    ("backward", 10.0, 120),
    ("stop", 0.0, 90),
    ("turn_left", 3.0, 60),
    ("stop", 0.0, 90),
    ("turn_right", 3.0, 60),
    ("stop", 0.0, 180),
)


def main() -> None:
    args, simulation_app = create_app()
    import carb
    from jetbot.sim.scene import (
        app_utils, enable_extension, RenderingManager, ViewportManager,
        IsaacEvents, SimulationManager, build_scene, update_follow_camera,
    )
    from jetbot.sim.drive import JetbotDrive, read_pose, log_phase_result
    callback_id = None
    try:
        simulation_app.set_setting("/app/window/drawMouse", True)
        enable_extension("omni.kit.livestream.app")

        robot = build_scene()
        drive = JetbotDrive(robot)
        print("Available DOFs:", robot.dof_names, flush=True)
        print("Wheel indices:", drive.wheel_indices.numpy(), flush=True)
        actions = {
            "forward": drive.forward,
            "backward": drive.backward,
            "turn_left": drive.turn_left,
            "turn_right": drive.turn_right,
        }

        if args.mode == "forward":
            drive.forward(10.0)
        app_utils.play()
        simulation_app.update()
        callback_id = SimulationManager.register_callback(
            drive.apply_targets, IsaacEvents.POST_PHYSICS_STEP
        )

        print(
            f"JetBot control ready: mode={args.mode}, "
            f"server={args.public_ip}:{args.signal_port}, media UDP={args.stream_port}",
            flush=True,
        )

        frame = 0
        phase_index = 0
        frames_left = 0
        start_pose = read_pose(robot)
        while simulation_app.is_running() and not simulation_app.is_exiting():
            if args.mode == "demo" and frames_left == 0:
                action, speed, frames_left = DEMO_PHASES[phase_index]
                start_pose = read_pose(robot)
                if action == "stop":
                    drive.stop()
                else:
                    actions[action](speed)
                print(f"COMMAND {action}: speed={speed:.1f} rad/s", flush=True)

            SimulationManager.step()
            RenderingManager.render()
            simulation_app.update()
            frame += 1

            if args.mode == "demo":
                frames_left -= 1
                if frames_left == 0:
                    log_phase_result(drive, action, start_pose, read_pose(robot))
                    phase_index = (phase_index + 1) % len(DEMO_PHASES)

            if args.follow_camera and frame % 30 == 0:
                positions, _ = robot.get_world_poses()
                update_follow_camera(positions.numpy()[0])

            if args.test_frames > 0 and frame >= args.test_frames:
                break
    except KeyboardInterrupt:
        carb.log_info("Stopping JetBot control")
    finally:
        try:
            if callback_id is not None:
                SimulationManager.deregister_callback(callback_id)
        finally:
            try:
                app_utils.stop()
            finally:
                simulation_app.close()
