"""Fixed-rate joint streaming with host-side speed and acceleration limits.

Each tick the servo reads feedback, asks the current `src.robot.arm.Action` what is due now, moves the command
toward it within the limits of `config/robot.yaml` (`limits`, the same for every policy), sends it and records it
with the action's source. Stale feedback, a missing or run-out action and a tracking error beyond
the tolerance all hold the arm, as does a fault the joint drivers or the gripper report: the command brakes to rest
and keeps being sent; a tracking error moves the command back to the measured joints, so the arm stops pushing
against what blocked it. A step that would take the arm deeper into a collision than it is now is not taken.
Leaving brakes to rest, stops sending and leaves the motors enabled; the next program starts at the measured
joints and the measured jaw opening.

The arm is any `src.robot.arm.Arm`. Units: joint radians and radians/second, gripper opening metres, seconds on
the host monotonic clock.
"""

from collections import deque
import time
from typing import Callable, Protocol

import numpy as np

from src.robot.arm import SOURCES, Action, Arm, Setpoint, check_action
from src.robot.model import joint_position_limits
from src.utils.config import load

COLLISION_EPSILON_M = 1e-6  # Numerical slack when comparing two penetration depths, metres.
FEASIBLE_MARGIN = 1.001  # Rounding slack of a planned waypoint against the streaming limits.


class StaleFeedback(RuntimeError):
    """An arm cannot start or resume from an old measurement."""


class Pacer:
    """Wake a loop once per period (seconds). A late tick restarts the period from now: ticks that were
    missed are never sent back to back (on the real arm a 109 ms stall otherwise released five ticks
    within 5 ms, which streams commands far above the speed limit in wall time)."""

    def __init__(self, period_s: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.clock, self.sleep, self.period_s = clock, sleep, period_s
        self.deadline = self.clock()

    def wait(self) -> None:
        """Sleep until the next tick is due; ticks are never closer together than half a period."""
        self.deadline += self.period_s
        delay = self.deadline - self.clock()
        if delay > 0:
            self.sleep(delay)
        now = self.clock()
        # A wake-up that came late keeps the timetable only while the next tick still gets half a period:
        # on the real arm at 200 Hz the old timetable put a tick 1.8 ms after a late one.
        if now - self.deadline > self.period_s / 2:
            self.deadline = now


class CollisionCheck(Protocol):
    """Deepest unintended penetration (m) of one pose and the parts that touch."""

    def penetration(self, joints_rad: np.ndarray, gripper_m: float) -> tuple[float, str | None]:
        """Return the penetration beyond the tolerance and the touching parts."""
        ...


def acceleration_ticks(distance, increment):
    """Full acceleration ticks from rest whose triangular sum fits in the given distance."""
    return np.floor((np.sqrt(1 + 8 * distance / increment) - 1) / 2)


def limit_step(
    position: np.ndarray,
    velocity: np.ndarray,
    goal: np.ndarray,
    goal_velocity: np.ndarray | float,
    max_speed: float,
    max_acceleration: float,
    dt: float,
    joint_limits: np.ndarray,
    feedback: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one tick toward goal within the speed and acceleration limits.

    Braking is relative to the goal's own velocity: the command stops on a goal at rest and keeps up with a
    moving one.
    """
    distance = goal - position
    step = max_acceleration * dt

    def stopping_speed(remaining):
        # Full deceleration ticks after this one must fit in the remaining distance.
        ticks = acceleration_ticks(remaining, step * dt)
        return remaining / (dt * (ticks + 1)) + ticks * step / 2

    desired = goal_velocity + np.sign(distance) * stopping_speed(np.abs(distance))
    if feedback is not None:
        measured, travel, tolerance = feedback
        low = measured + np.minimum(travel, 0) - tolerance
        high = measured + np.maximum(travel, 0) + tolerance

        def bound(distance, displacement):
            # Brake to the stationary reference. A moving reference can advance the next step
            # up to its current position. When it recedes, brake and return to it.
            stopped = np.sign(distance) * stopping_speed(np.abs(distance))
            return np.where(distance <= 0, stopped, np.minimum(stopped + displacement / dt, distance / dt))

        desired = np.clip(desired, -bound(position - low, np.maximum(0, -travel)),
                          bound(high - position, np.maximum(0, travel)))
    # A moving target may keep going right up to a joint limit. The command must be able to stop there.
    boundary = np.where(desired > 0, joint_limits[:, 1], joint_limits[:, 0])
    speed = np.minimum(max_speed, stopping_speed(np.abs(boundary - position)))
    desired = np.clip(desired, -speed, speed)
    velocity = np.clip(velocity + np.clip(desired - velocity, -step, step), -max_speed, max_speed)
    # Roundoff on the last braking tick must not put the next plan's start outside the URDF.
    low, high = joint_limits.T
    return np.clip(position + velocity * dt, np.minimum(low, position), np.maximum(high, position)), velocity


class Servo:
    """Own the command sent to one arm: follow the current action within the limits, or hold."""

    def __init__(
        self,
        arm: Arm,
        record: Callable[[dict], None],
        *,
        source: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """`source` names the rows before the first action."""
        if source not in SOURCES:
            raise ValueError(f"Unknown action source: {source}")
        settings = load("robot")
        self.collision: CollisionCheck | None = None
        self.collision_depth = 0.0
        servo, limits = settings["servo"], settings["limits"]
        self.arm, self.record, self.clock, self.sleep = arm, record, clock, sleep
        self.period_s = 1 / servo["rate_hz"]
        self.max_speed = float(np.deg2rad(limits["max_joint_speed_deg_s"]))
        self.max_acceleration = float(np.deg2rad(limits["max_joint_acceleration_deg_s2"]))
        self.gripper_speed = settings["gripper"]["jog_speed_m_s"]
        self.gripper_max_m = settings["gripper"]["max_opening_m"]
        self.gripper_force_n = limits["gripper_force_n"]
        self.feedback_max_age_s = settings["protection"]["feedback_max_age_s"]
        self.response_ticks = round(servo["response_s"] / self.period_s)
        self.arrival_rad = np.deg2rad(servo["position_tolerance_deg"])
        tick = self.max_acceleration * self.period_s**2
        # Preserve the travel from rest through the first tick beyond arrival, including braking.
        self.start_rad = (1 + acceleration_ticks(self.arrival_rad, tick)) ** 2 * tick
        self.path_tolerance = float(np.deg2rad(settings["protection"]["tracking_tolerance_deg"]))
        self.joint_limits = np.array(joint_position_limits())
        self.source = source  # Of the latest action.
        self.action: Action | None = None
        self.stopped = False  # Set when the program leaves (`finish`).
        self.fault: str | None = None
        self.command = np.zeros(6)
        self.velocity = np.zeros(6)
        self.gripper_command = 0.0

    def start(self) -> None:
        """Begin at the measured joints and the measured jaw opening."""
        self._reset_joints()
        # The open jaws can read slightly past the commanded maximum; the command stays inside its range.
        self.gripper_command = min(max(float(self.feedback.gripper_m), 0.0), self.gripper_max_m)

    def watch_collisions(self, collision: CollisionCheck | None) -> None:
        """Check every later step against this model; the pose the arm is in now is where it may retreat to."""
        self.collision = collision
        self.collision_depth = (
            0.0 if collision is None else collision.penetration(self.command, self.gripper_command)[0]
        )

    def set_action(self, action: Action) -> None:
        """Follow this action from now on; ValueError when a waypoint is outside the joint or jaw limits."""
        check_action(action, self.joint_limits, self.gripper_max_m)
        self.action, self.source = action, action.source
        if action.freeze:
            self.velocity = np.zeros(6)

    def resume(self) -> None:
        """Clear a fault and continue from the measured joints, waiting for a new action."""
        self._reset_joints()
        self.action = None
        self.fault = None

    def step(self, *, plan_index: int | None = None, opening_m: float | None = None) -> dict:
        """Tick the current action. A planned path advances by sample index, independent of wall-clock jitter."""
        self.feedback = state = self.arm.read()
        now = self.clock()
        past = self.history[0]
        self.history.append(state)
        action = self.action
        if action is None:
            # Between plans the jaws may still be moving toward the previous goal.
            due = None if opening_m is None else Setpoint(None, opening_m, None)
        elif action.planned and plan_index is not None:
            due = Setpoint(action.joints_rad[plan_index], opening_m, None)
        else:
            due = action.at(now)
        stale = now - state.stamp_s > self.feedback_max_age_s
        error = float(np.max(np.abs(self.command - state.joints_rad)))
        if self.fault is None and state.fault is not None:
            # Hold the pose and the grip.
            self.fault = f"Arm hardware fault: {state.fault}"
        if state.gripper_enabled is False and action is not None and action.gripper_m is not None and due is not None:
            self.fault = self.fault or "The gripper reports itself disabled"
        # Stale joints say nothing about tracking; they hold the arm through the next clause instead.
        if self.fault is None and not stale and error > self.path_tolerance:
            self.fault = f"Tracking error {np.rad2deg(error):.1f} deg exceeds the path tolerance"
            # Hold where the arm is: a command left ahead of a blocked arm keeps pushing against the obstacle.
            self.command, self.velocity = state.joints_rad.copy(), np.zeros(6)
        hold = (
            self.fault
            or ("stopped" if self.stopped else None)
            or ("stale feedback" if stale else None)
        )
        if hold is None and due is None:
            hold = "no target" if action is None else "expired target"
        previous_command, previous_gripper = self.command, self.gripper_command
        goal, opening = (due.joints_rad, due.gripper_m) if hold is None else (None, None)
        goal_velocity = 0.0 if goal is None or due.velocity_rad_s is None else due.velocity_rad_s
        jaw_step = self.gripper_speed * self.period_s
        feedback = None
        if action is not None and action.source == "policy" and not action.planned:
            # Under constant acceleration from rest, the second response interval covers
            # (2² - 1²) times the first. Project signed net travel, never accumulated positive deltas.
            if goal is not None:
                travel = (state.joints_rad - past.joints_rad) * 3
                feedback = state.joints_rad, travel, self.start_rad
            if opening is not None:
                travel = (state.gripper_m - past.gripper_m) * 3
                opening = np.clip(opening,
                                  min(self.gripper_command, state.gripper_m - jaw_step + min(travel, 0)),
                                  max(self.gripper_command, state.gripper_m + jaw_step + max(travel, 0)))
        if opening is not None:
            self.gripper_command += float(np.clip(opening - self.gripper_command, -jaw_step, jaw_step))
        if goal is not None and action.planned:
            velocity = (goal - self.command) / self.period_s
            step = self.max_acceleration * self.period_s
            if np.any(np.abs(velocity) > self.max_speed * FEASIBLE_MARGIN) or np.any(
                np.abs(velocity - self.velocity) > step * FEASIBLE_MARGIN
            ):
                self.fault = hold = "Trajectory setpoint exceeds the streaming limits"
                goal = None
            else:
                self.command, self.velocity = goal.copy(), velocity
        elif goal is not None:
            self.command, self.velocity = limit_step(
                self.command,
                self.velocity,
                goal,
                goal_velocity,
                self.max_speed,
                self.max_acceleration,
                self.period_s,
                self.joint_limits,
                feedback,
            )
        if goal is None:
            brake = self.max_acceleration * self.period_s
            self.velocity = self.velocity - np.clip(self.velocity, -brake, brake)
            self.command = self.command + self.velocity * self.period_s
        if self.collision is not None and (
            not np.array_equal(self.command, previous_command) or self.gripper_command != previous_gripper
        ):
            depth, parts = self.collision.penetration(self.command, self.gripper_command)
            if depth > self.collision_depth + COLLISION_EPSILON_M:
                # The step would make the deepest contact deeper than it is now: stay. Other steps are allowed, so
                # the arm can back out where such steps lead out; escape from every pose is not guaranteed.
                self.command, self.gripper_command = previous_command, previous_gripper
                self.velocity = np.zeros(6)
                hold = f"collision: {parts}"
            else:
                self.collision_depth = depth
        self.arm.send(self.command, self.gripper_command, self.gripper_force_n)
        row = dict(
            t_s=now,
            source=self.source,
            details=action.details if action is not None and due is not None else None,
            velocity_rad_s=self.velocity.tolist(),
            hold=hold,
            fault=self.fault,
            target_gripper_m=None if due is None else due.gripper_m,
            command_rad=self.command.tolist(),
            command_gripper_m=self.gripper_command,
            command_gripper_force_n=self.gripper_force_n,
            target_rad=None if due is None or due.joints_rad is None else due.joints_rad.tolist(),
            measured_rad=state.joints_rad.tolist(),
            measured_gripper_m=state.gripper_m,
            measured_velocity_rad_s=None
            if state.velocities_rad_s is None
            else state.velocities_rad_s.tolist(),
            measured_effort_nm=None if state.efforts_nm is None else state.efforts_nm.tolist(),
            measured_gripper_force_n=state.gripper_force_n,
            gripper_enabled=state.gripper_enabled,
            feedback_stamp_s=state.stamp_s,
            tracking_error_rad=error,
        )
        self.record(row)
        return row

    def finish(self) -> None:
        """Brake to rest and stop sending; the motors stay enabled."""
        self.stopped = True
        while np.any(self.velocity != 0):
            self.step()
            self.sleep(self.period_s)

    def _reset_joints(self) -> None:
        """Start the position reference and its displacement history at the same fresh sample."""
        state = self.arm.read()
        if self.clock() - state.stamp_s > self.feedback_max_age_s:
            raise StaleFeedback("Arm feedback is stale; the servo did not start")
        self.feedback = state
        self.command, self.velocity = state.joints_rad.copy(), np.zeros(6)
        self.history = deque([state] * self.response_ticks, maxlen=self.response_ticks)
