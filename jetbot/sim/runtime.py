"""Explicit SimulationApp startup; call before importing scene or camera modules."""
import argparse
import os

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--public-ip",
        default=os.environ.get("ISAACSIM_STREAM_IP", "100.100.191.1"),
        help="Windows PC address reachable from the Mac (normally its Tailscale IP)",
    )
    parser.add_argument("--signal-port", type=int, default=49100)
    parser.add_argument("--stream-port", type=int, default=47998)
    parser.add_argument("--mode", choices=("demo", "forward", "idle"), default="demo")
    parser.add_argument("--scene-suite", choices=("baseline", "position-distance", "gap"), default="position-distance",
                        help="Scene comparison suite; baseline reproduces the earlier four captures")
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


def create_app():
    """Parse CLI arguments and start exactly one SimulationApp."""
    args = parse_args()
    from isaacsim import SimulationApp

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
    return args, SimulationApp(launch_config=launch_config)
