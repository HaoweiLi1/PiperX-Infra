"""The contract between policies, the servo and an arm: what is measured, what is requested and how it is sent.

Replace the arm by writing one class with `read()` and `send()` as `Arm` states them (`src.robot.agx_arm` is the
station arm, `MockArm` a simulated one) and naming it
in `src.robot.motion.station_arm`; its kinematic model is `src.utils.robot_model` and its limits are
`config/robot.yaml`. Add a way to control the arm by writing one `Policy`. Units: joint radians and
radians/second, gripper opening metres, forces newtons, seconds on the host monotonic clock.
"""

from dataclasses import dataclass
import time
from typing import Callable, Protocol

import numpy as np

# Name of this contract (`Policy`, `Action`, `Arm`, `ArmState`, `SOURCES`).
CONTRACT = "socialarm-arm"
# What can control the arm, as stored with every command: `program` is a program that runs planned steps,
# `check` the commissioning tool arm_check.
SOURCES = ("teleop", "policy", "program", "check")


@dataclass(frozen=True)
class ArmState:
    """Measured joints (rad), gripper opening (m) and the host monotonic time they were received (s).

    The optional fields are what the recorder stores next to the positions when the arm reports them:
    joint velocities (rad/s), joint torques (N m), gripper force (N) and whether the gripper is enabled.
    `fault` names the hardware faults the joint drivers and the gripper report, None when there are none.
    """

    joints_rad: np.ndarray
    gripper_m: float
    stamp_s: float
    velocities_rad_s: np.ndarray | None = None
    efforts_nm: np.ndarray | None = None
    gripper_force_n: float | None = None
    gripper_enabled: bool | None = None
    fault: str | None = None


class Arm(Protocol):
    """The hardware boundary: latest feedback in, one joint and gripper command out."""

    def read(self) -> ArmState:
        """Return the latest measured state."""
        ...

    def send(self, joints_rad: np.ndarray, gripper_m: float, gripper_force_n: float) -> None:
        """Send one joint command and one gripper opening with its force limit."""
        ...


@dataclass(frozen=True)
class Setpoint:
    """What an action asks for at one moment; None keeps the joints or the jaws where they are."""

    joints_rad: np.ndarray | None
    gripper_m: float | None
    velocity_rad_s: np.ndarray | None  # How fast the joint goal itself is moving; None for a place to stop at.


@dataclass(frozen=True)
class Action:
    """What a policy wants the arm to do: one waypoint or a chunk of them, each due at its own time.

    Waypoint i is due at `start_s + i * period_s`; between waypoints the servo interpolates, before the first it
    goes to the first. An action runs out `valid_s` after its last waypoint is due, and the arm then holds. A newer
    action replaces the older one. Teleoperation sends one waypoint every few milliseconds, a model a chunk at its
    own rate, a planner a whole motion with one waypoint per servo tick.
    """

    joints_rad: np.ndarray | None  # (n, 6) joint waypoints; None keeps the joints and moves only the jaws.
    gripper_m: np.ndarray | None  # (n,) openings; None keeps the jaws' current goal.
    source: str  # One of SOURCES; stored with every command this action leads to.
    start_s: float
    valid_s: float
    period_s: float = 0.0
    # Velocity of a single moving waypoint (a hand that is moving, not a place to stop), radians/second: the
    # command then keeps up with it instead of braking toward every waypoint.
    velocity_rad_s: np.ndarray | None = None
    # Waypoints of src.robot.planner, checked against collisions and timed inside the limits: they are followed
    # exactly, one per tick, and Stop brakes along them. All others are smoothed by the servo.
    planned: bool = False
    freeze: bool = False  # First stop the command where it is (a released teleoperation deadman).
    details: dict | None = None  # Flags of the policy that the recorder stores with each command.

    def progress(self, now_s: float) -> tuple[int, float] | None:
        """Return the last index and fractional waypoint index, or None after expiry."""
        rows = self.joints_rad if self.joints_rad is not None else self.gripper_m
        last = 0 if rows is None else len(rows) - 1
        if now_s - self.start_s > last * self.period_s + self.valid_s:
            return None
        place = 0.0 if last == 0 else min(max((now_s - self.start_s) / self.period_s, 0.0), float(last))
        return last, place

    def at(self, now_s: float) -> Setpoint | None:
        """Return what is due now, or None once the action has run out."""
        progress = self.progress(now_s)
        if progress is None:
            return None
        last, place = progress
        lower = int(place)
        upper, share = min(lower + 1, last), place - lower

        def due(values):
            """Interpolate the waypoints at this place."""
            return None if values is None else values[lower] + share * (values[upper] - values[lower])

        opening = due(self.gripper_m)
        return Setpoint(due(self.joints_rad), None if opening is None else float(opening), self.velocity_rad_s)


def waypoint(joints_rad, gripper_m: float | None, source: str, start_s: float, valid_s: float, **fields) -> Action:
    """Return an action of one waypoint; fields are further ones of `Action`."""
    return Action(None if joints_rad is None else np.asarray(joints_rad, float)[None],
                  None if gripper_m is None else np.array([gripper_m], float), source, start_s, valid_s, **fields)


class Policy(Protocol):
    """Anything that controls the arm: the leader arm, Quest 3, a model, or whatever is added next.

    `src.robot.control.follow` asks it every `period_s` seconds and sends the answer to the arm. How it decides,
    and which sensors it reads for that (a hand-moved arm, a headset, cameras and a model), is its own business.
    A program that runs planned steps sends the same `Action` through `src.robot.motion.ArmMotion`.
    """

    period_s: float

    def act(self, state: dict, now_s: float) -> Action | None:
        """Return a new action, or None to let the current one go on until it runs out.

        `state` is the latest servo row (src.robot.servo.Servo.step): command, measured state, hold and fault.
        """
        ...


class ActionRejected(ValueError):
    """A valid request the arm cannot execute, such as a target beyond a joint limit."""


def check_action(action: Action, joint_limits: np.ndarray, gripper_max_m: float) -> None:
    """ValueError unless every waypoint is finite and inside the joint limits and the jaws' range."""
    joints, gripper = action.joints_rad, action.gripper_m
    if joints is not None:
        if joints.ndim != 2 or joints.shape[1] != 6 or not len(joints) or not np.isfinite(joints).all():
            raise ValueError("An action needs waypoints of six finite joints")
        outside = np.any((joints < joint_limits[:, 0]) | (joints > joint_limits[:, 1]), axis=0)
        if outside.any():
            names = ", ".join(f"J{i + 1}" for i in np.flatnonzero(outside))
            raise ActionRejected(f"Waypoints must stay inside the model limits for {names}")
    if gripper is not None:
        if gripper.ndim != 1 or not len(gripper) or not np.isfinite(gripper).all():
            raise ValueError("An action needs finite gripper openings")
        if np.any(gripper < 0) or np.any(gripper > gripper_max_m):
            raise ActionRejected(f"An action needs gripper openings between 0 and {gripper_max_m} m")
    count = None if joints is None else len(joints)
    if count is not None and gripper is not None and len(gripper) != count:
        raise ValueError("The joints and openings of an action must have one length")
    if action.source not in SOURCES:
        raise ValueError(f"Unknown action source: {action.source}")
    if max(count or 0, 0 if gripper is None else len(gripper)) > 1 and not action.period_s > 0:
        raise ValueError("An action of several waypoints needs a positive period")
    if action.velocity_rad_s is not None and (
        np.shape(action.velocity_rad_s) != (6,) or not np.isfinite(action.velocity_rad_s).all()
    ):
        raise ValueError("The velocity of a waypoint must be six finite numbers")


class MockArm:
    """Simulated arm without CAN: measured joints follow the last command with a first-order lag."""

    def __init__(
        self,
        joints_rad: np.ndarray,
        gripper_m: float,
        *,
        lag_s: float = 0.1,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.clock = clock
        self.lag_s = lag_s
        self.joints_rad = np.asarray(joints_rad, float).copy()
        self.gripper_m = float(gripper_m)
        self.command = self.joints_rad.copy()
        self.gripper_command = self.gripper_m
        self.updated_s = clock()
        self.sent: list[tuple[np.ndarray, float, float]] = []

    def read(self) -> ArmState:
        """Advance the simulated joints to now and return them as fresh feedback."""
        now = self.clock()
        gain = 1 - np.exp(-(now - self.updated_s) / self.lag_s)
        previous = self.joints_rad
        self.joints_rad = self.joints_rad + gain * (self.command - self.joints_rad)
        self.gripper_m += gain * (self.gripper_command - self.gripper_m)
        velocity = (
            (self.joints_rad - previous) / (now - self.updated_s) if now > self.updated_s else np.zeros(6)
        )
        self.updated_s = now
        return ArmState(self.joints_rad.copy(), float(self.gripper_m), now, velocity, np.zeros(6), 0.0, True)

    def send(self, joints_rad: np.ndarray, gripper_m: float, gripper_force_n: float) -> None:
        """Accept one command as the new setpoint."""
        self.read()
        self.command = np.asarray(joints_rad, float).copy()
        self.gripper_command = float(gripper_m)
        self.sent.append((self.command.copy(), self.gripper_command, float(gripper_force_n)))
