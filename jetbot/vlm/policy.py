"""One perception decision, one deterministic action. Offline evaluation only."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class CorridorPolicy:
    # Measured current JetBot mesh width; callers can supply another robot's width.
    robot_width_m: float = 0.13340556641332113
    margin_per_side_m: float = 0.05
    lookahead_m: float = 2.5
    version: str = "straight_corridor_v1"

    def __post_init__(self):
        values = (self.robot_width_m, self.margin_per_side_m, self.lookahead_m)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Policy dimensions must be finite")
        if self.robot_width_m <= 0 or self.lookahead_m <= 0 or self.margin_per_side_m < 0:
            raise ValueError("Policy requires positive width/lookahead and nonnegative margin")

    def to_dict(self):
        return {**asdict(self), "corridor_width_m": self.robot_width_m + 2 * self.margin_per_side_m,
                "offline_only": True, "actions": {"YES": "STOP", "NO": "FORWARD", "UNKNOWN": "STOP", "invalid_or_error": "STOP"}}

    def question(self):
        return (
            "This is a stationary JetBot's forward-facing camera. Evaluate ONE fixed ground corridor: "
            f"from the robot's front edge to {self.lookahead_m:.5f} meters straight ahead, "
            f"centered on its current forward direction, with total width {self.robot_width_m + 2 * self.margin_per_side_m:.5f} meters "
            f"(robot width {self.robot_width_m:.5f} meters plus {self.margin_per_side_m:.5f} meters clearance on each side). "
            "Does any solid obstacle occupy ANY part of this corridor? An obstacle in the corridor "
            "counts even if it is not immediately close. An obstacle entirely to either side does NOT count. "
            "Ignore floor markings and the robot's own body. Do not judge the whole image or consider turning. "
            "Answer YES if blocked, NO only if the full corridor is clearly free, or UNKNOWN if the image "
            "does not let you determine clearance or distance. Reply with exactly one word: YES, NO, or UNKNOWN."
        )


def decision_to_action(raw):
    """Never infer a clear path from malformed output. This does not actuate wheels."""
    valid = isinstance(raw, str) and raw in ("YES", "NO", "UNKNOWN")
    return {"raw": raw, "valid": valid, "blocked": raw if valid else "UNKNOWN",
            "action": "FORWARD" if raw == "NO" else "STOP", "action_source": "deterministic_policy",
            "reason": {"YES": "blocked_corridor", "NO": "model_reports_clear_corridor", "UNKNOWN": "uncertain_corridor"}.get(raw if valid else None, "invalid_response_or_error")}


def expected_blocked(scene, geometry, policy):
    """Privileged scene geometry is for scoring only, never for action selection."""
    center = scene["box_center"]
    if center is None:
        return "NO"
    bounds = geometry["robot_bounds_world_m"]
    lane_y = (bounds["min"][1] + bounds["max"][1]) / 2
    front_x = bounds["max"][0]
    angle = math.radians(geometry["box_yaw_deg"])
    half_box = geometry["box_size_m"] * (abs(math.cos(angle)) + abs(math.sin(angle))) / 2
    half_lane = policy.robot_width_m / 2 + policy.margin_per_side_m
    x, y, _ = center
    overlap = (x + half_box >= front_x and x - half_box <= front_x + policy.lookahead_m
               and y + half_box >= lane_y - half_lane and y - half_box <= lane_y + half_lane)
    return "YES" if overlap else "NO"
