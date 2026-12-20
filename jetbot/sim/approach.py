"""Pure measured-goal control for the fixed, obstacle-free approach experiment."""
import math
import numpy as np

# Wheel commands in rad/s, distances in metres.
CRUISE_WHEEL_RAD_S = 10.
FINAL_WHEEL_RAD_S = 3.      # floor that keeps the last centimetres from stalling
SLOWDOWN_DISTANCE_M = .15   # ramp length measured from the goal tolerance
GOAL_TOLERANCE_M = .025
ALIGN_RAD = .06


def turn_threshold(distance):
    """Heading error that justifies stopping to turn. Near the goal a larger angle
    still passes within 60% of the goal tolerance, so keep rolling."""
    return max(ALIGN_RAD, math.asin(min(1., .6*GOAL_TOLERANCE_M/max(distance, 1e-9))))


def forward_speed(distance):
    ratio = float(np.clip((distance-GOAL_TOLERANCE_M)/SLOWDOWN_DISTANCE_M, 0., 1.))
    return FINAL_WHEEL_RAD_S+(CRUISE_WHEEL_RAD_S-FINAL_WHEEL_RAD_S)*ratio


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
    if distance <= GOAL_TOLERANCE_M:
        return 'ARRIVED', 0., 0., distance
    if abs(error) > turn_threshold(distance):
        # Slows as alignment nears. Short stop/start pulses stalled near 0.30 rad/s in the real Isaac test.
        # Keep useful wheel speed until aligned; recheck the angle every physics step.
        turn = math.copysign(float(np.clip(2*abs(error), .8, 1.2)), error)
        return 'TURN', -turn, turn, distance
    speed = forward_speed(distance)
    correction = float(np.clip(3*error, -.05*speed, .05*speed))
    # The faster wheel, including steering, never exceeds the cruise limit.
    speed = min(speed, CRUISE_WHEEL_RAD_S-abs(correction))
    return 'FORWARD', speed-correction, speed+correction, distance


def observed_clearance(candidates, position, footprint):
    radius = math.hypot(max(abs(footprint['front']), abs(footprint['rear'])), footprint['width']/2)
    if not candidates:
        return None
    cloud = np.concatenate([c['cloud'][:, :2] for c in candidates])
    return float(np.min(np.linalg.norm(cloud-np.asarray(position)[:2], axis=1)))-radius
