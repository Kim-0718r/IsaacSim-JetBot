"""Isaac scene helpers. Import only after create_app()."""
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


def update_follow_camera(position: np.ndarray) -> None:
    """Move the camera with the robot while preserving the same viewing angle."""
    ViewportManager.set_camera_view(
        "/OmniverseKit_Persp",
        eye=[float(position[0]) + 2.2, float(position[1]) + 2.2, 1.6],
        target=[float(position[0]), float(position[1]), 0.15],
    )
