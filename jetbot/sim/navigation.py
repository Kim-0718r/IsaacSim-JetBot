"""Conservative experimental local motion gate. No simulator imports or hidden labels."""
import math
import numpy as np
from jetbot.experiments.depth import unproject, connected_regions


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
        smooth=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(heights,1,mode="edge"),(3,3)),axis=(-2,-1))
        low_patch=area & (x>.10) & (smooth>.004) & (smooth<=.025)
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


def straight_wheel_targets(position, yaw, origin, origin_yaw, speed=2.5):
    """Small heading/cross-track corrections, not obstacle avoidance or route planning."""
    dx,dy=np.asarray(position)[:2]-np.asarray(origin)[:2]
    lateral=-dx*math.sin(origin_yaw)+dy*math.cos(origin_yaw)
    heading=math.remainder(yaw-origin_yaw,math.tau)
    if not all(math.isfinite(v) for v in (lateral,heading,speed)) or abs(lateral)>.04 or abs(heading)>.20:
        return 0.,0.,{"valid":False,"lateral_m":float(lateral),"heading_rad":heading}
    desired=-math.atan2(lateral,.25)
    correction=float(np.clip(4.*(desired-heading),-.75,.75))
    return speed-correction,speed+correction,{"valid":True,"lateral_m":float(lateral),"heading_rad":heading}
