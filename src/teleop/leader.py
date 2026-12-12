"""Leader-arm teleoperation as a policy: the measured pose of a hand-moved arm becomes the follower's action.

Input: the leader's passive CAN feedback (src.robot.dual_feedback) and the measured offset between the two
arms' encoders (config/teleop.yaml `leader.alignment`). Output: one waypoint per servo tick, with joints in radians
inside the URDF limits, the speed the leader is moving at and a gripper opening in metres. Nothing is sent to the
leader; limits, collision checks and holds are the servo's, as for every other policy.

The follower goes to the leader's pose through a first-order low-pass filter (`leader.smoothing_s`); 0 follows the
pose itself.
"""

import json
import math
from collections.abc import Callable

import numpy as np

from src.robot.arm import Action, waypoint
from src.utils.config import load
from src.utils.paths import REPO_ROOT


class LeaderLost(RuntimeError):
    """The leader arm's feedback is missing or stale."""


class LeaderArm:
    """Follow the leader arm's smoothed pose; a `src.robot.arm.Policy`."""

    def __init__(self, read: Callable[[], dict], joint_limits: np.ndarray, gripper_max_m: float):
        """`read` returns the leader's state (src.robot.dual_feedback.DualFeedback.read_leader)."""
        settings = load("teleop")["leader"]
        alignment = json.loads((REPO_ROOT / settings["alignment"]).read_text())
        self.offset_rad = np.deg2rad(np.asarray(alignment["left_minus_right_deg"], float))
        if self.offset_rad.shape != (6,) or not np.isfinite(self.offset_rad).all():
            raise ValueError("The leader alignment must hold six finite joint offsets in degrees")
        self.read, self.joint_limits, self.gripper_max_m = read, joint_limits, gripper_max_m
        self.period_s = 1 / load("robot")["servo"]["rate_hz"]  # Every servo tick gets the leader's newest pose.
        self.timeout_s = settings["timeout_s"]
        self.smoothing_s, self.velocity_gain = settings["smoothing_s"], settings["velocity_gain"]
        self._motion = np.zeros((2, 6))  # Smoothed pose (rad) and velocity (rad/s).
        self._last_s = -math.inf

    def act(self, state: dict, now_s: float) -> Action:
        """Return the leader's pose and speed for the follower, stopped at the URDF limits.

        The jaws keep their command when the leader reports no gripper. LeaderLost without fresh feedback.
        """
        leader = self.read()
        if not leader["fresh"]:
            raise LeaderLost(f"Leader arm lost: {leader['error']}")
        motion = np.array([np.asarray(leader["joint_positions_rad"], float) + self.offset_rad,
                           leader["joint_velocities_rad_s"]])
        elapsed, self._last_s = now_s - self._last_s, now_s
        if self.smoothing_s == 0 or elapsed > self.timeout_s:  # After a pause the filter starts at the leader's pose.
            self._motion = motion
        else:
            self._motion = self._motion + (1 - math.exp(-elapsed / self.smoothing_s)) * (motion - self._motion)
        pose, speed = self._motion
        joints = np.clip(pose, *self.joint_limits.T)
        # A joint stopped at a limit is a place to stop, also while the leader moves on.
        velocity = np.where(joints == pose, self.velocity_gain * speed, 0.0)
        opening = leader.get("gripper_opening_m")
        return waypoint(joints, None if opening is None else min(opening, self.gripper_max_m), "teleop", now_s,
                        self.timeout_s, velocity_rad_s=velocity, details=dict(input="leader"))
