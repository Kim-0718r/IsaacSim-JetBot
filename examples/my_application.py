"""Isaac Sim 6.2 Standalone example with WebRTC livestreaming.

Run this file only with Isaac Sim's bundled ``python.bat``.  The companion
``run_my_application.bat`` does that automatically.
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
        help="IP address reachable from the Mac (normally this PC's Tailscale IP)",
    )
    parser.add_argument("--signal-port", type=int, default=49100)
    parser.add_argument("--stream-port", type=int, default=47998)
    parser.add_argument(
        "--test-frames",
        type=int,
        default=0,
        help="Exit automatically after this many frames; 0 keeps running",
    )
    args, _ = parser.parse_known_args()
    return args


args = parse_args()

# These settings are applied before the livestream extension starts.  This is
# the same launch pattern as Isaac Sim 6.2's bundled livestream.py sample.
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

# Isaac Sim modules must be imported only after SimulationApp is created.
import numpy as np

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube, DistantLight, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.experimental.utils.app import enable_extension
from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
from isaacsim.core.simulation_manager import SimulationManager


def build_scene() -> RigidPrim:
    stage_utils.create_new_stage()

    GroundPlane("/World/GroundPlane", positions=[0.0, 0.0, 0.0])
    light = DistantLight("/World/DistantLight")
    light.set_intensities(500)

    blue = PreviewSurfaceMaterial("/World/Materials/Blue")
    blue.set_input_values("diffuseColor", [0.05, 0.2, 1.0])

    cube_shape = Cube(
        paths="/World/FancyCube",
        positions=np.array([[0.0, 0.0, 1.5]]),
        sizes=0.5,
    )
    cube_shape.apply_visual_materials(blue)
    GeomPrim(paths=cube_shape.paths, apply_collision_apis=True)
    cube_rigid = RigidPrim(paths=cube_shape.paths)

    ViewportManager.set_camera_view(
        "/OmniverseKit_Persp",
        eye=[3.0, 3.0, 2.2],
        target=[0.0, 0.0, 0.5],
    )
    return cube_rigid


cube: RigidPrim | None = None

try:
    # Show the full GUI and mouse cursor in the remote WebRTC client.
    simulation_app.set_setting("/app/window/drawMouse", True)
    enable_extension("omni.kit.livestream.app")

    cube = build_scene()
    SimulationManager.set_physics_dt(1.0 / 60.0)
    app_utils.play()
    simulation_app.update()

    print("\n" + "=" * 72)
    print("Isaac Sim Standalone + WebRTC is ready.")
    print(f"Mac client address : {args.public_ip}")
    print(f"Signaling (TCP)    : {args.signal_port}")
    print(f"Media (UDP)        : {args.stream_port}")
    print("Stop server        : Ctrl+C")
    print("=" * 72 + "\n", flush=True)

    frame = 0
    while simulation_app.is_running() and not simulation_app.is_exiting():
        SimulationManager.step()
        RenderingManager.render()
        simulation_app.update()
        frame += 1

        if frame % 120 == 0 and SimulationManager.is_simulating():
            positions, _ = cube.get_world_poses()
            linear_velocities, _ = cube.get_velocities()
            print(
                f"frame={frame} position={positions.numpy()[0]} "
                f"velocity={linear_velocities.numpy()[0]}",
                flush=True,
            )

        if args.test_frames > 0 and frame >= args.test_frames:
            print(f"Smoke test completed after {frame} frames.", flush=True)
            break

except KeyboardInterrupt:
    print("Stopping Isaac Sim...", flush=True)
finally:
    app_utils.stop()
    simulation_app.close()
