"""Grasp postures and bounded joint-space transitions of the D-R2 controller.

A tilts the current approach down without extra roll; B levels the approach and the jaw opening. The
transition is planned once, validated along its whole joint interpolation and advanced only while the
caller's tracked grip is held. No hardware is accessed. Poses are 4x4 `base_link` transforms of the TCP
in metres; joints are radians; times are seconds.
"""

import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from src.robot.ik import Chain

POSTURE_REGULARIZATION = 0.002  # Residual weight of one radian of joint distance in the posture solve.
POSTURE_TOLERANCE_RAD = math.radians(1.0)  # A posture solution must reach the requested rotation this well.
PATH_SAMPLES = 21  # Joint interpolation samples checked for TCP travel and speed.


def grasp_rotation(flange: np.ndarray, position: np.ndarray, mode: str) -> np.ndarray:
    """Tilt flange +Z down by the shortest rotation, or level the +Z approach and the +X jaw opening.

    `flange` is the 3x3 flange rotation and `position` the TCP position (m), both in `base_link`.
    """
    if mode == "vertical":
        down = np.array([0.0, 0.0, -1.0])
        axis = np.cross(flange[:, 2], down)
        sine = np.linalg.norm(axis)
        cosine = float(flange[:, 2] @ down)
        if sine < 1e-8:
            # Already down: keep the whole wrist orientation. Up: pitch about the jaw opening.
            return (
                flange.copy()
                if cosine > 0
                else Rotation.from_rotvec(np.pi * flange[:, 0]).as_matrix() @ flange
            )
        return Rotation.from_rotvec(axis / sine * math.atan2(sine, cosine)).as_matrix() @ flange
    forward = flange[:, 2].copy()
    forward[2] = 0
    if np.linalg.norm(forward) < 0.2:
        # Approach nearly vertical: face outward from the base instead.
        forward = np.array([position[0], position[1], 0.0])
    if np.linalg.norm(forward) < 1e-6:
        forward = np.array([1.0, 0.0, 0.0])
    forward /= np.linalg.norm(forward)
    lateral = np.cross([0.0, 0.0, 1.0], forward)
    # The jaws open along flange +X: level that axis, not flange +Y (which stacks the jaws vertically).
    candidates = [
        np.column_stack([sign * lateral, np.cross(forward, sign * lateral), forward]) for sign in (1, -1)
    ]
    return min(candidates, key=lambda rotation: Rotation.from_matrix(rotation @ flange.T).magnitude())


class GraspAssist:
    """Run a one-shot, grip-driven posture transition, then return the wrist to hand following."""

    def __init__(self) -> None:
        self.mode = "free"
        self.rotation: np.ndarray | None = None
        self.pending = False
        self.path: dict | None = None
        self.message = ""

    def select(self, mode: str, pose: np.ndarray, tool_rotation: np.ndarray) -> None:
        """Choose a downward or horizontal approach from the current TCP pose."""
        self.mode = mode
        self.rotation = grasp_rotation(pose[:3, :3] @ tool_rotation.T, pose[:3, 3], mode) @ tool_rotation
        self.pending = True
        self.path = None
        self.message = {"vertical": "Pitch down, jaw direction kept", "parallel": "Horizontal side grasp"}[
            mode
        ]

    def interrupt(self) -> None:
        """Drop an interrupted path; the next grip replans from the held joint command."""
        if self.path is not None:
            self.pending = True
        self.path = None

    def plan(
        self,
        chain: Chain,
        joints_rad: np.ndarray,
        *,
        adjustment_m: float,
        max_linear_speed: float,
        max_angular_speed: float,
        max_joint_speed: float,
        max_joint_acceleration: float,
        max_evaluations: int,
        time_budget_s: float,
    ) -> bool:
        """Find one nearby posture and validate the whole bounded joint interpolation to it."""
        assert self.rotation is not None
        self.pending = False
        start = chain.fk(joints_rad)
        target = start.copy()
        target[:3, :3] = self.rotation
        try:
            result = chain.solve(
                target,
                joints_rad,
                rotation_weight=1.0,
                max_evaluations=max_evaluations,
                regularization=POSTURE_REGULARIZATION,
                deadline_s=time.perf_counter() + time_budget_s,
            )
        except TimeoutError:
            self.message = "Posture solver busy; release and select again."
            return False
        goal = chain.fk(result.x)
        if Rotation.from_matrix(self.rotation @ goal[:3, :3].T).magnitude() > POSTURE_TOLERANCE_RAD:
            self.message = "Move inward, then select the posture again."
            return False
        delta = result.x - joints_rad
        max_joint = float(np.max(np.abs(delta)))
        linear, angular = 0.0, 0.0
        for fraction in np.linspace(0, 1, PATH_SAMPLES):
            pose, jacobian = chain.fk_jacobian(joints_rad + delta * fraction)
            if np.linalg.norm(pose[:3, 3] - start[:3, 3]) > adjustment_m:
                self.message = "Move inward, then select the posture again."
                return False
            twist = jacobian @ delta
            linear = max(linear, float(np.linalg.norm(twist[:3])))
            angular = max(angular, float(np.linalg.norm(twist[3:])))
        # A small sampling margin keeps the sampled Cartesian path below the limits.
        speed = min(
            max_linear_speed / max(1.05 * linear, 1e-9),
            max_angular_speed / max(1.05 * angular, 1e-9),
            max_joint_speed / max(max_joint, 1e-9),
        )
        self.path = dict(
            start=joints_rad.copy(),
            delta=delta,
            progress=0.0,
            velocity=0.0,
            speed=speed,
            acceleration=max_joint_acceleration / max(max_joint, 1e-9),
        )
        self.message = "Adjusting posture; release grip to stop."
        return True

    def advance(self, dt: float) -> np.ndarray:
        """Advance the planned joint interpolation within its speed and acceleration bounds."""
        path = self.path
        assert path is not None
        remaining = 1 - path["progress"]
        acceleration = path["acceleration"]
        braking = (
            2
            * acceleration
            * remaining
            / (math.sqrt((acceleration * dt) ** 2 + 2 * acceleration * remaining) + acceleration * dt)
        )
        desired = min(path["speed"], braking)
        path["velocity"] += float(np.clip(desired - path["velocity"], -acceleration * dt, acceleration * dt))
        path["progress"] = min(1.0, path["progress"] + path["velocity"] * dt)
        joints = path["start"] + path["delta"] * path["progress"]
        if 1 - path["progress"] < 1e-7:
            joints = path["start"] + path["delta"]
            self.path = None
            self.mode = "free"
            self.rotation = None
            self.message = "Posture reached; the wrist follows the right hand again."
        return joints
