"""Conservative experimental local motion gate. No simulator imports or hidden labels."""
import math
import numpy as np
from jetbot.experiments.depth import unproject, connected_regions


def _count3x3(mask):
    padded = np.pad(mask, 1, mode="edge").astype(np.uint8)
    rows = padded[:-2]+padded[1:-1]+padded[2:]
    return rows[:, :-2]+rows[:, 1:-1]+rows[:, 2:]


def local_gate(depth, calibration, pose, footprint, *, horizon=.45, age_s=0., max_age_s=.25, low_height_guard=True):
    result = {"decision": "UNKNOWN", "reason": "invalid_or_stale_depth", "horizon_m": horizon,
              "age_s": age_s, "coverage": 0., "nearest_obstacle_m": None,
              "blind_prefix_m": .10, "margin_per_side_m": .05,
              "policy_version": "local_v3_connected_low_surface" if low_height_guard else "local_v1"}
    if depth is None or not math.isfinite(age_s) or age_s < 0 or age_s > max_age_s:
        return result
    points, valid = unproject(depth, calibration)
    position, yaw = pose
    delta = points[..., :2]-np.asarray(position)[:2]
    c, s = math.cos(yaw), math.sin(yaw)
    x = delta[..., 0]*c+delta[..., 1]*s-footprint["front"]
    y = -delta[..., 0]*s+delta[..., 1]*c
    half = footprint["width"]/2+.05
    # Two-pixel lateral allowance and nominal 3-sigma 5mm depth noise budget.
    uncertainty = .015 + 2*horizon/calibration["fx"]
    area = valid & (x > .02) & (x <= horizon) & (np.abs(y) <= half+uncertainty)
    obstacles = area & (points[..., 2] > .025) & (points[..., 2] < .8)
    if np.count_nonzero(obstacles) >= 5:
        result.update(decision="BLOCKED", reason="observed_corridor_obstacle",
                      nearest_obstacle_m=float(x[obstacles].min()))
        return result
    if low_height_guard:
        # A coherent 3x3 elevated patch is ambiguous, not certified floor.
        # This threshold was added after the 10mm diagnostic failure; needs new held-out validation.
        heights=np.where(valid,points[...,2],0.)
        # The 3x3 median exceeds a height exactly when at least 5 of 9 values do (no sorting).
        low_patch=area & (x>.10) & (_count3x3(heights>.004)>=5) & (_count3x3(heights>.025)<5)
        if connected_regions(low_patch,minimum=20):
            result.update(reason="ambiguous_low_surface",low_surface_pixels=int(low_patch.sum()))
            return result
    # Require floor observations throughout bins, not only many nearby pixels.
    # The near blind prefix is explicit and remains a limitation of this prototype.
    ground = area & (np.abs(points[..., 2]) < .015) & (np.abs(y) <= half)
    bins_x = np.linspace(.10, horizon, 8)
    bins_y = np.linspace(-half, half, 6)
    counts, _, _ = np.histogram2d(x[ground], y[ground], bins=(bins_x, bins_y))
    coverage = float(np.mean(counts >= 2))
    result.update(coverage=coverage, uncertainty_m=uncertainty)
    if coverage >= .90:
        result.update(decision="CLEAR", reason="local_floor_coverage_and_no_observed_obstacle")
    else:
        result["reason"] = "insufficient_floor_coverage_or_occlusion"
    return result


class FrameGuard:
    """Reject the depth frame already seen once the wheels have moved since it arrived.

    Stopping does not make that frame fresh again; only a different frame does.
    A robot that never moved may legitimately see an identical static frame.
    """
    def __init__(self):
        self.previous, self.moved = None, False

    def mark_motion(self):
        self.moved = True

    def accept(self, depth):
        if self.moved and self.previous is not None and np.array_equal(depth, self.previous, equal_nan=True):
            return False
        self.previous, self.moved = depth, False
        return True


class CommandLease:
    """A FORWARD command expires on simulation time AND real elapsed time."""
    def __init__(self):
        self.sim_until = self.wall_until = -1.

    def allow(self, sim_time, wall_time, duration=.20):
        self.sim_until = sim_time+duration
        self.wall_until = wall_time+.75

    def active(self, sim_time, wall_time):
        return sim_time < self.sim_until and wall_time < self.wall_until

    def stop(self):
        self.sim_until = self.wall_until = -1.


# Side detours, judged from one stationary observation. Nothing here commands the wheels.
BYPASS_MARGIN_M, BYPASS_MIN_FLOOR = .05, .95
BYPASS_OFFSETS_M = (.25, .32, .40, .48)


def swept_check(obstacles, floor_seen, origin, start, end, footprint):
    """One straight leg of the body outline plus margin, with rotation room at its end.

    obstacles are observed XY points; floor_seen(points) says which XY points showed floor.
    Floor closer than the camera's blind prefix around the first position is not asked for.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    half = footprint["width"]/2+BYPASS_MARGIN_M
    body = math.hypot(max(abs(footprint["rear"]), abs(footprint["front"])), footprint["width"]/2)
    radius, front = body+BYPASS_MARGIN_M, footprint["front"]
    length = float(np.linalg.norm(end-start))
    axis = (end-start)/length
    side = np.array([-axis[1], axis[0]])
    along, across = (obstacles-start) @ axis, np.abs((obstacles-start) @ side)
    beside = (along > 0) & (along < length+front)
    at_end = np.linalg.norm(obstacles-end, axis=1)
    hits = int(np.count_nonzero((beside & (across < half)) | (at_end < radius)))
    clearances = [float(across[beside].min())-footprint["width"]/2 if np.any(beside) else math.inf,
                  float(at_end.min())-body if len(obstacles) else math.inf]
    a = np.arange(0, length+front, .02)
    b = np.arange(-half, half+1e-9, .02)
    samples = (start+a[:, None, None]*axis+b[None, :, None]*side).reshape(-1, 2)
    g = np.arange(-radius, radius+1e-9, .02)
    disk = np.array([(x, y) for x in g for y in g if x*x+y*y <= radius*radius])+end
    samples = np.concatenate((samples, disk))
    samples = samples[np.linalg.norm(samples-np.asarray(origin), axis=1) > front+.10]
    coverage = float(np.mean(floor_seen(samples))) if len(samples) else 1.
    if hits >= 5:
        status, reason = "BLOCKED", "observed_obstacle_in_swept_area"
    elif coverage < BYPASS_MIN_FLOOR:
        status, reason = "UNKNOWN", "floor_not_observed"
    else:
        status, reason = "PASS", "floor_observed_and_clear"
    minimum = min(clearances)
    return {"status": status, "reason": reason, "length_m": length, "floor_coverage": coverage,
            "min_clearance_m": None if math.isinf(minimum) else minimum}


def bypass_candidates(depth, calibration, pose, footprint, goal):
    """Direct path plus one left and one right detour waypoint beside the first obstacle.

    PASS certifies only the leg to the waypoint and finds no *observed* obstacle after it.
    The second leg usually lies behind the obstacle and must be observed again there.
    """
    points, valid = unproject(depth, calibration)
    position, yaw = pose
    origin = np.asarray(position, dtype=float)[:2]
    goal = np.asarray(goal, dtype=float)[:2]
    if not (np.all(np.isfinite(origin)) and np.all(np.isfinite(goal)) and math.isfinite(yaw)):
        raise ValueError("Pose and goal must be finite")
    if np.linalg.norm(goal-origin) < .02:  # No leg to judge, and nothing to drive.
        arrived = {"status": "ARRIVED", "reason": "goal_at_current_position"}
        return {"direct": arrived, "left": None, "right": None, "waypoint_distance_m": None,
                "rear_observed": False, "shortest_pass": None}
    raised = valid & (points[..., 2] > .025) & (points[..., 2] < .8)
    obstacles = points[..., :2][raised]
    inverse = np.linalg.inv(np.asarray(calibration["camera_to_world_row"]))
    floor = valid & (np.abs(points[..., 2]) < .015)

    def floor_seen(xy):
        camera = np.column_stack((xy, np.zeros(len(xy)), np.ones(len(xy)))) @ inverse
        distance = -camera[:, 2]
        safe = np.where(distance > 1e-6, distance, 1.)
        u = np.rint(calibration["fx"]*camera[:, 0]/safe+calibration["cx"]-.5).astype(int)
        v = np.rint(-calibration["fy"]*camera[:, 1]/safe+calibration["cy"]-.5).astype(int)
        inside = (distance > 1e-6) & (u >= 0) & (u < calibration["width"]) & (v >= 0) & (v < calibration["height"])
        seen = np.zeros(len(xy), dtype=bool)
        seen[inside] = floor[v[inside], u[inside]]
        return seen

    forward = (goal-origin)/np.linalg.norm(goal-origin)
    left = np.array([-forward[1], forward[0]])
    direct = swept_check(obstacles, floor_seen, origin, origin, goal, footprint)
    along, across = (obstacles-origin) @ forward, np.abs((obstacles-origin) @ left)
    blocking = along[(along > footprint["front"]) & (across < footprint["width"]/2+BYPASS_MARGIN_M)]
    reach = float(np.percentile(blocking, 1))+.10 if len(blocking) >= 5 else float(np.linalg.norm(goal-origin))/2
    report = {"direct": direct, "waypoint_distance_m": reach, "rear_observed": False}
    rank = {"PASS": 0, "UNKNOWN": 1, "BLOCKED": 2}
    for name, sign in (("left", 1), ("right", -1)):
        tried = []
        for offset in BYPASS_OFFSETS_M:
            waypoint = origin+reach*forward+sign*offset*left
            first = swept_check(obstacles, floor_seen, origin, origin, waypoint, footprint)
            second = swept_check(obstacles, floor_seen, origin, waypoint, goal, footprint)
            status, reason = first["status"], first["reason"]
            if second["status"] == "BLOCKED" and status != "BLOCKED":
                status, reason = "BLOCKED", "observed_obstacle_after_waypoint"
            margins = [m for m in (first["min_clearance_m"], second["min_clearance_m"]) if m is not None]
            tried.append({"status": status, "reason": reason, "offset_m": offset,
                          "waypoint_world_xy_m": waypoint.tolist(), "distance_m": first["length_m"]+second["length_m"],
                          "min_clearance_m": min(margins) if margins else None,
                          "first_leg": first, "second_leg": second})
        report[name] = min(tried, key=lambda t: (rank[t["status"]], t["offset_m"]))
    passing = [n for n in ("left", "right") if report[n]["status"] == "PASS"]
    report["shortest_pass"] = min(passing, key=lambda n: report[n]["distance_m"]) if passing else None
    return report


# In-place turns of a detour, judged from every depth frame of that detour (static world).
TURN_MARGIN_M, TURN_MIN_FLOOR, TURN_MIN_IN_VIEW = .05, .95, .60
TURN_CELL_M = .02
# The camera returns no depth closer than 0.10 m (image rows from about 310 down). What would
# project nearer was never measurable, so it counts as unobserved, not as missing floor.
NEAR_DEPTH_M = .11


class TurnMemory:
    """Floor and raised points seen so far, kept so that what left the view still counts.

    All depth pixels are used, not object candidates, so a small obstacle is not lost.
    """
    def __init__(self):
        self.floor, self.raised, self.views = set(), {}, []

    @staticmethod
    def _keys(xy):
        cells = np.floor(xy/TURN_CELL_M).astype(np.int64)
        return cells[:, 0]*1_000_000+cells[:, 1]

    def add(self, depth, calibration, pose, footprint):
        points, valid = unproject(depth, calibration)
        position, yaw = pose
        delta = points[..., :2]-np.asarray(position)[:2]
        ahead = delta[..., 0]*math.cos(yaw)+delta[..., 1]*math.sin(yaw)
        seen = valid & (ahead > footprint["front"]+.02)  # Never the robot's own body.
        self.floor.update(np.unique(self._keys(points[seen & (np.abs(points[..., 2]) < .015)][:, :2])).tolist())
        raised = seen & (points[..., 2] > .025) & (points[..., 2] < .8)
        for key, count in zip(*np.unique(self._keys(points[raised][:, :2]), return_counts=True)):
            # The most one frame showed: repeating a few noisy pixels must not add up.
            self.raised[int(key)] = max(self.raised.get(int(key), 0), int(count))
        self.views.append((np.linalg.inv(np.asarray(calibration["camera_to_world_row"])), calibration))

    def check(self, position, yaw, footprint):
        """CLEAR, BLOCKED or UNKNOWN for turning the body around its current position.

        CLEAR: no observed obstacle in the swept circle and the part of it that a camera frame
        covered shows floor. The share no frame covered (rear, sides) is reported, not certified.
        """
        origin = np.asarray(position, dtype=float)[:2]
        radius = math.hypot(max(abs(footprint["rear"]), abs(footprint["front"])), footprint["width"]/2)+TURN_MARGIN_M
        low, high = np.floor((origin-radius)/TURN_CELL_M), np.floor((origin+radius)/TURN_CELL_M)
        grid = np.stack(np.meshgrid(np.arange(low[0], high[0]+1), np.arange(low[1], high[1]+1)), axis=-1).reshape(-1, 2)
        centres = (grid+.5)*TURN_CELL_M
        inside = np.linalg.norm(centres-origin, axis=1) <= radius
        centres = centres[inside]
        keys = self._keys(centres)
        hits = sum(self.raised.get(int(k), 0) for k in keys)
        delta = centres-origin
        ahead = delta[:, 0]*math.cos(yaw)+delta[:, 1]*math.sin(yaw)
        side = -delta[:, 0]*math.sin(yaw)+delta[:, 1]*math.cos(yaw)
        body = (ahead >= footprint["rear"]) & (ahead <= footprint["front"]) & (np.abs(side) <= footprint["width"]/2)
        ring, keys = centres[~body], keys[~body]
        world = np.column_stack((ring, np.zeros(len(ring)), np.ones(len(ring))))
        in_view = np.zeros(len(ring), dtype=bool)
        for inverse, calibration in self.views:
            camera = world @ inverse
            distance = -camera[:, 2]
            safe = np.where(distance > 1e-6, distance, 1.)
            u = calibration["fx"]*camera[:, 0]/safe+calibration["cx"]
            v = -calibration["fy"]*camera[:, 1]/safe+calibration["cy"]
            in_view |= ((distance >= NEAR_DEPTH_M) & (u >= 0) & (u < calibration["width"])
                        & (v >= 0) & (v < calibration["height"]))
        floor = np.array([int(k) in self.floor for k in keys])
        in_view |= floor
        share = float(np.mean(in_view))
        coverage = float(np.mean(floor[in_view])) if in_view.any() else 0.
        if hits >= 5:
            status, reason = "BLOCKED", "observed_obstacle_in_turn_circle"
        elif share < TURN_MIN_IN_VIEW:
            status, reason = "UNKNOWN", "turn_circle_not_in_view"
        elif coverage < TURN_MIN_FLOOR:
            status, reason = "UNKNOWN", "turn_floor_not_observed"
        else:
            status, reason = "CLEAR", "turn_circle_clear_where_observed"
        return {"status": status, "reason": reason, "radius_m": radius, "obstacle_points": int(hits),
                "in_view_share": share, "floor_coverage": coverage, "unobserved_share": 1.-share}
