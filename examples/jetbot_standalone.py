"""Jetbot Standalone + WebRTC example for Isaac Sim 6.2.

This is the Standalone equivalent of the BaseSample ``HelloWorld`` example.
Run it through ``start_remote.bat`` so Windows launches it in the interactive
desktop session required by the WebRTC video encoder.
"""

from __future__ import annotations

import argparse
import os

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--public-ip",
        default=os.environ.get("ISAACSIM_STREAM_IP", "100.100.191.1"),
        help="Windows PC address reachable from the Mac (normally its Tailscale IP)",
    )
    parser.add_argument("--signal-port", type=int, default=49100)
    parser.add_argument("--stream-port", type=int, default=47998)
    parser.add_argument(
        "--test-frames",
        type=int,
        default=0,
        help="Exit automatically after this many frames; 0 keeps running",
    )
    parser.add_argument(
        "--follow-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the viewport camera centered on the moving Jetbot",
    )
    args, _ = parser.parse_known_args()
    return args


args = parse_args()

# The WebRTC settings must be supplied before the livestream extension starts.
launch_config = {
    "headless": True,
    "hide_ui": False,
    "width": 1280,
    "height": 720,
    "window_width": 1920,
    "window_height": 1080,
    "renderer": "RealTimePathTracing",
    "display_options": 3286,
    "multi_gpu": False,
    "active_cuda_gpus": [0],
    "extra_args": [
        f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={args.public_ip}",
        f"--/exts/omni.kit.livestream.app/primaryStream/signalPort={args.signal_port}",
        f"--/exts/omni.kit.livestream.app/primaryStream/streamPort={args.stream_port}",
        "--/exts/omni.kit.livestream.app/primaryStream/streamType=webrtc",
        "--/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=true",
    ],
}

simulation_app = SimulationApp(launch_config=launch_config)

# Omniverse/Isaac imports must come after SimulationApp has been created.
import carb
import numpy as np

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.experimental.utils.app import enable_extension
from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
from isaacsim.core.simulation_manager import IsaacEvents, PhysicsScene, SimulationManager
from isaacsim.storage.native import get_assets_root_path


ROBOT_PATH = "/World/Fancy_Robot"
WHEEL_NAMES = ["left_wheel_joint", "right_wheel_joint"]
WHEEL_VELOCITY_RAD_S = 10.0

jetbot: Articulation | None = None
wheel_indices = None
physics_callback_id: int | None = None


def build_scene() -> Articulation:
    """Create the ground, Jetbot, lighting, physics, and camera."""
    stage_utils.create_new_stage()
    stage_utils.set_stage_up_axis("Z")
    stage_utils.set_stage_units(meters_per_unit=1.0)

    assets_root = get_assets_root_path()
    if assets_root is None:
        raise RuntimeError("Could not find the Isaac Sim assets root")

    stage_utils.add_reference_to_stage(
        usd_path=assets_root + "/Isaac/Environments/Grid/default_environment.usd",
        path="/World/ground",
    )
    stage_utils.add_reference_to_stage(
        usd_path=assets_root + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda",
        path=ROBOT_PATH,
    )

    jetbot_xform = XformPrim(ROBOT_PATH, reset_xform_op_properties=True)
    jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]], dtype=np.float32))

    light = DomeLight("/World/DomeLight")
    light.set_intensities(500)

    # BaseSample normally initializes physics for extension examples.  A
    # Standalone script must set it explicitly before the timeline starts.
    if SimulationManager.get_active_physics_engine() == "newton":
        PhysicsScene("/World/physicsScene").set_dt(1.0 / 240.0)
        robot = Articulation(ROBOT_PATH)
        robot.set_dof_max_efforts([400.0, 400.0])
        robot.set_dof_armatures([1.0, 1.0])
    else:
        SimulationManager.set_physics_dt(1.0 / 60.0)
        robot = Articulation(ROBOT_PATH)

    ViewportManager.set_camera_view(
        "/OmniverseKit_Persp",
        eye=[2.2, 2.2, 1.6],
        target=[0.0, 0.0, 0.15],
    )
    return robot


def send_robot_actions(dt: float, context: object) -> None:
    """Keep both Jetbot wheels moving forward after every physics step."""
    del dt, context
    if jetbot is None or wheel_indices is None:
        return
    velocities = np.array(
        [[WHEEL_VELOCITY_RAD_S, WHEEL_VELOCITY_RAD_S]],
        dtype=np.float32,
    )
    jetbot.set_dof_velocity_targets(velocities=velocities, dof_indices=wheel_indices)


def update_follow_camera(position: np.ndarray) -> None:
    """Move the camera with the robot while preserving the same viewing angle."""
    ViewportManager.set_camera_view(
        "/OmniverseKit_Persp",
        eye=[float(position[0]) + 2.2, float(position[1]) + 2.2, 1.6],
        target=[float(position[0]), float(position[1]), 0.15],
    )


try:
    simulation_app.set_setting("/app/window/drawMouse", True)
    enable_extension("omni.kit.livestream.app")

    jetbot = build_scene()
    wheel_indices = jetbot.get_dof_indices(WHEEL_NAMES)
    print("Available DOFs:", jetbot.dof_names, flush=True)
    print("Wheel indices:", wheel_indices.numpy(), flush=True)

    app_utils.play()
    simulation_app.update()

    physics_callback_id = SimulationManager.register_callback(
        send_robot_actions,
        IsaacEvents.POST_PHYSICS_STEP,
    )

    initial_positions, _ = jetbot.get_world_poses()
    initial_position = initial_positions.numpy()[0].copy()

    print("\n" + "=" * 72)
    print("Jetbot Standalone + WebRTC is ready.")
    print(f"Mac client address : {args.public_ip}")
    print(f"Signaling (TCP)    : {args.signal_port}")
    print(f"Media (UDP)        : {args.stream_port}")
    print(f"Wheel velocity     : {WHEEL_VELOCITY_RAD_S} rad/s")
    print(f"Follow camera      : {args.follow_camera}")
    print("Stop server        : .\\stop_remote.bat")
    print("=" * 72 + "\n", flush=True)

    frame = 0
    while simulation_app.is_running() and not simulation_app.is_exiting():
        SimulationManager.step()
        RenderingManager.render()
        simulation_app.update()
        frame += 1

        if frame % 30 == 0:
            positions, _ = jetbot.get_world_poses()
            position = positions.numpy()[0]
            if args.follow_camera:
                update_follow_camera(position)

            if frame % 120 == 0:
                distance = float(np.linalg.norm(position[:2] - initial_position[:2]))
                print(
                    f"frame={frame} position={position} distance_xy={distance:.3f} m",
                    flush=True,
                )

        if args.test_frames > 0 and frame >= args.test_frames:
            positions, _ = jetbot.get_world_poses()
            distance = float(np.linalg.norm(positions.numpy()[0, :2] - initial_position[:2]))
            if distance <= 0.01:
                raise RuntimeError(f"Jetbot did not move enough during smoke test: {distance:.4f} m")
            print(
                f"Smoke test completed after {frame} frames; Jetbot moved {distance:.3f} m.",
                flush=True,
            )
            break

except KeyboardInterrupt:
    carb.log_info("Stopping Jetbot Standalone application")
finally:
    if physics_callback_id is not None:
        SimulationManager.deregister_callback(physics_callback_id)
    app_utils.stop()
    simulation_app.close()
