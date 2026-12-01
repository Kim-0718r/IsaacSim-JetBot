"""Pure measured-goal control for the fixed, obstacle-free approach experiment."""
import math
import numpy as np


def match_target(candidates, anchor, tolerance=.22):
    """Associate depth regions in world coordinates; never use changing C1/C2 IDs."""
    matches = [c for c in candidates if np.linalg.norm(
        np.median(c['cloud'][:, :2], axis=0)-np.asarray(anchor)[:2]) <= tolerance]
    return matches[0] if len(matches) == 1 else None


def goal_command(position, yaw, goal):
    delta = np.asarray(goal)[:2]-np.asarray(position)[:2]
    if not np.isfinite(delta).all() or not math.isfinite(yaw):
        raise ValueError('Nonfinite goal or pose')
    distance = float(np.linalg.norm(delta))
    error = math.remainder(math.atan2(delta[1], delta[0])-yaw, math.tau)
    if distance <= .025:
        return 'ARRIVED', 0., 0., distance
    if abs(error) > .06:
        # Short stop/start pulses stalled near 0.30 rad/s in the real Isaac test.
        # Keep useful wheel speed until aligned; recheck the angle every physics step.
        turn = math.copysign(float(np.clip(2*abs(error), .8, 1.2)), error)
        return 'TURN', -turn, turn, distance
    speed = min(10., max(15, distance*10))
    correction = float(np.clip(3*error, -.5, .5))
    return 'FORWARD', speed-correction, speed+correction, distance


def observed_clearance(candidates, position, footprint):
    radius = math.hypot(max(abs(footprint['front']), abs(footprint['rear'])), footprint['width']/2)
    if not candidates:
        return None
    cloud = np.concatenate([c['cloud'][:, :2] for c in candidates])
    return float(np.min(np.linalg.norm(cloud-np.asarray(position)[:2], axis=1)))-radius
