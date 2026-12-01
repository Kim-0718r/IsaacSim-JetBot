"""Pure geometry for controlled obstacle tests; no simulator/model imports."""
import math

BOX_SIZE = 0.36
BOX_YAW_DEG = 25.0
SAFETY_MARGIN = 0.05
SIDE_GAP = 0.10
DISTANCES = (("near", 0.9), ("middle", 1.4), ("far", 2.0))


def gap_cases(robot_min, robot_max, camera_xyz):
    """Two axis-aligned cubes; freeze 24 cases before measuring any depth."""
    required = robot_max[1] - robot_min[1] + 2 * SAFETY_MARGIN
    lane = (robot_min[1] + robot_max[1]) / 2
    specs = [("body_too_narrow", .10, 0), ("margin_too_narrow", .18, 0),
             ("below_limit", required-.02, 0), ("at_limit", required, 0),
             ("above_limit", required+.02, 0), ("wide", .34, 0),
             ("wide_shift_left", .34, .12), ("wide_shift_right", .34, -.12)]
    cases = []
    for name, gap, offset in specs:
        for band, distance in DISTANCES:
            x = camera_xyz[0] + distance
            left = [x, lane+offset+gap/2+BOX_SIZE/2, BOX_SIZE/2]
            right = [x, lane+offset-gap/2-BOX_SIZE/2, BOX_SIZE/2]
            clearance = gap/2 - abs(offset) - required/2
            expected = "CLEAR" if clearance > .005 else "BLOCKED" if clearance < -.005 else "UNKNOWN"
            cases.append({"name": f"{name}_{band}", "box_center": left, "box_centers": [left, right],
                          "gap_m": gap, "gap_offset_m": offset, "distance_band": band,
                          "expected_position": "PAIR", "expected_blocked": "NO" if clearance > 0 else "YES",
                          "expected_gap_decision": expected, "true_min_clearance_m": clearance})
    return cases


def box_half_extent(size=BOX_SIZE, yaw_deg=BOX_YAW_DEG):
    angle = math.radians(yaw_deg)
    return size * (abs(math.cos(angle)) + abs(math.sin(angle))) / 2


def blocks_corridor(box_x, box_y, robot_min, robot_max):
    """Axis-aligned footprint overlap for a straight +X sweep, not collision dynamics."""
    half = box_half_extent()
    return (
        box_x + half >= robot_max[0]
        and box_y + half >= robot_min[1] - SAFETY_MARGIN
        and box_y - half <= robot_max[1] + SAFETY_MARGIN
    )


def position_distance_cases(robot_min, robot_max, camera_xyz):
    width = robot_max[1] - robot_min[1]
    if not 0.05 < width < 1.0:
        raise ValueError(f"Unexpected JetBot width: {width}")
    lane_y = (robot_min[1] + robot_max[1]) / 2
    lateral = width / 2 + SAFETY_MARGIN + box_half_extent() + SIDE_GAP
    cases = [{"name": "open", "box_center": None, "distance_band": "none",
              "expected_position": "NONE", "expected_blocked": "NO"}]
    for side, sign in (("left", 1), ("center", 0), ("right", -1)):
        for band, distance in DISTANCES:
            xyz = [camera_xyz[0] + distance, lane_y + sign * lateral, BOX_SIZE / 2]
            blocked = blocks_corridor(xyz[0], xyz[1], robot_min, robot_max)
            cases.append({
                "name": f"{side}_{band}", "box_center": xyz, "distance_band": band,
                "expected_position": side.upper(), "expected_blocked": "YES" if blocked else "NO",
                "camera_forward_ground_distance_m": distance,
                "camera_to_box_center_distance_m": math.dist(camera_xyz, xyz),
                "robot_front_to_box_aabb_m": xyz[0] - box_half_extent() - robot_max[0],
            })
    return cases
