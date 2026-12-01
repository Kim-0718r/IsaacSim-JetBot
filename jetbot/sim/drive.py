"""Wheel commands and pose measurements; no SimulationApp side effects."""
from __future__ import annotations
import math
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaacsim.core.experimental.prims import Articulation

WHEEL_NAMES = ["left_wheel_joint", "right_wheel_joint"]

class JetbotDrive:
    """Store wheel targets in rad/s and apply them after each physics step."""

    def __init__(self, robot: Articulation) -> None:
        self.robot = robot
        self.wheel_indices = robot.get_dof_indices(WHEEL_NAMES)
        self._targets = np.zeros((1, 2), dtype=np.float32)

    def set_wheel_velocities(self, left: float, right: float) -> None:
        targets = np.array([[left, right]], dtype=np.float32)
        if not np.isfinite(targets).all():
            raise ValueError("Wheel targets must be finite")
        self._targets = targets

    def forward(self, speed: float) -> None:
        speed = abs(speed)
        self.set_wheel_velocities(speed, speed)

    def backward(self, speed: float) -> None:
        speed = abs(speed)
        self.set_wheel_velocities(-speed, -speed)

    def turn_left(self, speed: float) -> None:
        speed = abs(speed)
        self.set_wheel_velocities(-speed, speed)

    def turn_right(self, speed: float) -> None:
        speed = abs(speed)
        self.set_wheel_velocities(speed, -speed)

    def stop(self) -> None:
        self.set_wheel_velocities(0.0, 0.0)

    def apply_targets(self, dt: float, context: object) -> None:
        self.robot.set_dof_velocity_targets(
            velocities=self._targets, dof_indices=self.wheel_indices
        )


def read_pose(robot: Articulation) -> tuple[np.ndarray, float]:
    positions, orientations = robot.get_world_poses()
    w, x, y, z = orientations.numpy()[0]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return positions.numpy()[0].copy(), yaw


def log_phase_result(
    drive: JetbotDrive,
    action: str,
    start_pose: tuple[np.ndarray, float],
    end_pose: tuple[np.ndarray, float],
) -> None:
    position, yaw = start_pose
    end_position, end_yaw = end_pose
    dx, dy = (end_position - position)[:2]
    forward_m = dx * math.cos(yaw) + dy * math.sin(yaw)
    yaw_change = math.remainder(end_yaw - yaw, math.tau)
    wheels = drive.robot.get_dof_velocities(dof_indices=drive.wheel_indices).numpy()[0]
    print(
        f"RESULT {action}: forward={forward_m:+.3f} m "
        f"yaw={math.degrees(yaw_change):+.1f} deg "
        f"actual_wheels=({wheels[0]:+.2f}, {wheels[1]:+.2f}) rad/s",
        flush=True,
    )
