"""Quest 3 teleoperation as a policy: headset packets in, arm actions out, with vibration feedback.

Input: the controllers' latest poses from the headset page (src.teleop.vr_server) and the arm's latest row.
Output: the waypoints the controller decides (src.teleop.controller) and, in `events`, the button events left for
the program. Joints are radians, gripper openings metres, times seconds.
"""

import queue

import numpy as np

from src.robot.arm import Action, waypoint
from src.teleop.controller import QuestTeleop, TeleopStep
from src.teleop.vr_server import VRServer
from src.utils.config import load


class QuestPolicy:
    """Let the controller decide one waypoint per period from the headset; a `src.robot.arm.Policy`."""

    def __init__(self, teleop: QuestTeleop, vr: VRServer):
        settings = load("teleop")
        self.teleop, self.vr = teleop, vr
        self.period_s = 1 / settings["rate_hz"]
        self.timeout_s = settings["headset"]["timeout_s"]
        self.events: queue.Queue[str] = queue.Queue()
        self.step: TeleopStep | None = None  # The last decision, for the operator's status.
        self._last_s: float | None = None
        self._last_deadman = False
        self._last_ik_ok = True

    def act(self, state: dict, now_s: float) -> Action:
        """Read the headset and the arm's state and let the controller decide."""
        elapsed = self.period_s if self._last_s is None else now_s - self._last_s
        self._last_s = now_s
        left, right, head_quaternion, age = self.vr.latest()
        if age > self.timeout_s:
            left = right = head_quaternion = None  # Stale headset data holds the arm.
        step = self.teleop.step(
            np.asarray(state["command_rad"]), state["command_gripper_m"], np.asarray(state["measured_rad"]),
            left, right, head_quaternion, elapsed,
        )
        self.step = step
        for name in step.events:
            self.events.put(name)
        if step.home_reached:
            self.events.put("home_reached")
        if step.deadman and not self._last_deadman:
            self.vr.haptic("right", 0.25, 30)
        if not step.ik_ok and self._last_ik_ok:
            self.vr.haptic("right", 0.8, 120)
        self._last_deadman, self._last_ik_ok = step.deadman, step.ik_ok
        return waypoint(
            step.joints_rad, step.gripper_m, "teleop", now_s, self.timeout_s, freeze=step.freeze,
            details=dict(
                input="quest",
                tracking=step.tracking,
                deadman=step.deadman,
                ik_ok=step.ik_ok,
                homing=step.homing,
                frame_calibrated=self.teleop.frame_calibrated,
                gripper_hold=self.teleop.gripper_hold,
                grasp_mode=self.teleop.grasp.mode,
                advancing=self.teleop.advancing,
                posture_transition=self.teleop.grasp.path is not None,
            ),
        )
