"""Shared RGB camera helpers. Import only after create_app()."""
import numpy as np
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from jetbot.sim.scene import ROBOT_PATH

HEIGHT, WIDTH = 360, 640

def make_front_camera(include_depth=False):
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    annotators = ["rgb", "distance_to_image_plane"] if include_depth else ["rgb"]

    stage = omni.usd.get_context().get_stage()
    robot = stage.GetPrimAtPath(ROBOT_PATH)
    robot_prims = list(Usd.PrimRange(robot))
    cameras = [prim for prim in robot_prims if prim.IsA(UsdGeom.Camera)]
    print(f"JetBot USD cameras: {[str(prim.GetPath()) for prim in cameras]}", flush=True)

    for prim in cameras:
        if prim.GetPath().name == "jetbot_camera" and prim.GetParent().GetName() == "rgb_camera":
            camera_path = str(prim.GetPath())
            camera = RtxCamera(camera_path, tick_rate=15.0)
            sensor = CameraSensor(camera, resolution=(HEIGHT, WIDTH), annotators=annotators)
            return stage, camera_path, sensor

    # Mount a dedicated sensor on variants without the built-in RGB camera.
    bodies = [prim for prim in robot_prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    chassis = next(
        (prim for prim in bodies if prim.GetName().lower() in {"chassis", "base_link", "chassis_link", "jetbot_chassis"}),
        None,
    )
    if chassis is None:
        non_wheels = [prim for prim in bodies if not any(part in prim.GetName().lower() for part in ("wheel", "caster"))]
        if len(non_wheels) != 1:
            raise RuntimeError(f"Cannot identify JetBot chassis: {[str(prim.GetPath()) for prim in bodies]}")
        chassis = non_wheels[0]

    camera_path = str(chassis.GetPath().AppendChild("FrontRgbCamera"))
    camera = RtxCamera(
        camera_path,
        tick_rate=15.0,
        translations=[[0.13, 0.0, 0.11]],
        # USD camera -Z looks along JetBot +X. Camera +Y points up (+Z).
        orientations=[[0.5, 0.5, -0.5, -0.5]],
    )
    camera.camera.set_focal_lengths(18.0)
    camera.camera.set_clipping_ranges(0.01, 100.0)
    return stage, camera_path, CameraSensor(camera, resolution=(HEIGHT, WIDTH), annotators=annotators)


def depth_calibration(stage, camera_path):
    """USD row-vector transform; depth is optical-axis distance, in stage meters."""
    camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
    prim = camera.GetPrim()
    optics = {a.GetName(): str(a.Get()) for a in prim.GetAttributes()
              if any(k in a.GetName().lower() for k in ("lens", "distortion", "projection"))}
    if camera.GetProjectionAttr().Get() != "perspective":
        raise ValueError(f"Depth unprojection requires perspective: {optics}")
    for name, value in optics.items():
        if name.lower().endswith("projectiontype") and value not in ("pinhole", "None", ""):
            raise ValueError(f"Unsupported lens: {optics}")
        if name.lower().endswith("lensdistortion:model") and value not in ("pinhole", "None", "none", ""):
            raise ValueError(f"Unsupported lens distortion: {optics}")
    focal = float(camera.GetFocalLengthAttr().Get())
    horizontal = float(camera.GetHorizontalApertureAttr().Get())
    vertical = float(camera.GetVerticalApertureAttr().Get())
    if abs(camera.GetHorizontalApertureOffsetAttr().Get()) > 1e-6 or abs(camera.GetVerticalApertureOffsetAttr().Get()) > 1e-6:
        raise ValueError("Offset lenses require explicit calibration")
    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return {"depth_type": "distance_to_image_plane", "units": "meters", "height": HEIGHT, "width": WIDTH,
            "fx": WIDTH * focal / horizontal, "fy": HEIGHT * focal / vertical,
            "cx": WIDTH / 2, "cy": HEIGHT / 2,
            "camera_to_world_row": [list(row) for row in transform], "optics": optics}


def read_depth(sensor):
    data, _ = sensor.get_data("distance_to_image_plane")
    if data is None:
        raise RuntimeError("Depth frame unavailable")
    depth = np.asarray(data.numpy()).squeeze()
    if depth.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Unexpected depth shape: {depth.shape}")
    return depth.astype(np.float32, copy=True)


def add_visual_markers(stage):
    for name, lateral, color in (
        ("LeftMarker", 0.24, (1.0, 0.12, 0.04)),
        ("RightMarker", -0.24, (0.04, 0.35, 1.0)),
    ):
        cube = UsdGeom.Cube.Define(stage, f"/World/{name}")
        cube.CreateSizeAttr(0.16)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.9, lateral, 0.08))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def read_rgb(sensor):
    data, _ = sensor.get_data("rgb")
    if data is None:
        return None
    image = data.numpy()
    if not image.size:
        return None
    if image.shape[:2] != (HEIGHT, WIDTH) or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Unexpected RGB frame shape: {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB frame dtype: {image.dtype}")
    return np.ascontiguousarray(image[..., :3])
