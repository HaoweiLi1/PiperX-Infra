"""Open the arm, and run planned step motions on it.

`open_arm` is how every program gets its arm. A `Policy` moves it through src.robot.control.follow (the leader arm,
Quest 3, models). A program that runs steps plans them with `ArmMotion.planner` (src.robot.planner) and runs them
here as one planned `Action` each, waiting for its end (aligning with the leader arm, bringing the arm to a pose before a policy
starts). Running a plan hands it to the arm's control process (src.robot.control), which sends one sample per
tick, so the arm follows exactly the samples that were checked and planning here cannot delay a tick; the
end is confirmed on the measured joints. A tracking error beyond the tolerance stops the arm, as it does
for every other action. Stop brakes a running plan to rest along its path and
holds the grip. If the control loop ends on an error, the arm keeps holding its last command, and the motion
layer reports the error and refuses every later motion. Joints are radians, gripper openings metres, times
seconds.
"""

import functools
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.robot.agx_arm import AgxArm
from src.robot.arm import Action, Arm, MockArm
from src.robot.control import ArmLink, ControlSpec
from src.robot.ik import Chain
from src.robot.planner import Planner
from src.utils.config import load

WAIT_POLL_S = 0.005  # Polling period of a caller waiting for a motion, seconds.


def station_arm() -> Callable[[], Arm]:
    """Return the factory of the station arm's driver; another driver is named here."""
    return functools.partial(AgxArm, load("robot")["can"]["arm"])


def open_arm(source: str, backend: str, start_rad, opening_m: float) -> "ArmMotion":
    """Return the started arm of one program; its commands are published for the recorder as `source`.

    backend `real` is the station arm (config/robot.yaml can.arm): its control process claims the CAN
    interface. `sim` is a simulated arm that starts at start_rad
    (radians) with the jaws at opening_m (metres).
    """
    if backend == "real":
        arm = station_arm()
    elif backend == "sim":
        arm = functools.partial(MockArm, np.asarray(start_rad, float), opening_m)
    else:
        raise ValueError("The arm backend must be real or sim")
    motion = ArmMotion(ControlSpec(arm, source, Path(load("robot")["servo"]["telemetry_path"]),
                                   simulation=backend == "sim"), Planner(Chain.station()))
    motion.start()
    return motion


class ArmMotion(ArmLink):
    """Run planned motions through the control process of one arm (src.robot.control)."""

    def __init__(self, spec: ControlSpec, planner: Planner):
        super().__init__(spec)
        robot = load("robot")
        self.planner = planner
        self.arrival_timeout_s = robot["motion"]["arrival_timeout_s"]

    # ---- State ----

    def status(self) -> dict:
        """Return the command the servo holds and the measured feedback.

        `joint_positions_rad` is the command the servo holds now, the start of the next plan, also right
        after `resume` moved it to the measured joints; `measured_joint_positions_rad` and
        `joint_efforts_nm` are the feedback of the last tick.
        """
        row = self.row
        return dict(
            fresh=self.stopped is None and row["hold"] != "stale feedback",
            fault=self.stopped or row["fault"],
            hold=row["hold"],
            joint_positions_rad=row["command_rad"],
            measured_joint_positions_rad=row["measured_rad"],
            joint_efforts_nm=row["measured_effort_nm"],
            received_monotonic_s=row["feedback_stamp_s"],
            gripper_opening_m=row["measured_gripper_m"],
            gripper_command_m=row["command_gripper_m"],
        )

    def feedback(self) -> dict:
        """Return the measured joints and joint torques with their receive time, for contact estimates."""
        row = self.row
        return dict(
            fresh=self.stopped is None and row["hold"] != "stale feedback",
            received_monotonic_s=row["feedback_stamp_s"],
            joint_positions_rad=row["measured_rad"],
            joint_efforts_nm=row["measured_effort_nm"],
            gripper_opening_m=row["measured_gripper_m"],
            gripper_enabled=row["gripper_enabled"],
        )

    # ---- Execution ----

    def execute(self, plan: dict, interrupted: Callable[[], bool], start_tolerance_rad: float | None = None) -> None:
        """Run a plan and confirm arrival on the measured joints; an interruption brakes it to rest on its path.

        The measured joints must be within start_tolerance_rad of the plan's start (the servo's position
        tolerance unless given), or StartDrifted (src.robot.control) is raised before anything moves.
        ValueError when the command moved since planning, when the servo refuses a sample or when the
        measured joints do not arrive.
        """
        positions = plan["positions"]
        tolerance = self.planner.position_tolerance if start_tolerance_rad is None else start_tolerance_rad
        action = Action(positions, None, self.spec.source, time.monotonic(), self.period_s, period_s=self.period_s,
                        planned=True)
        number = self.request("act", action=action, start_tolerance_rad=tolerance)

        def ended() -> bool:
            """Return whether this plan's motion has ended."""
            row = self.row
            return row["plan"] == number and row["plan_state"] != "running"

        self._wait(ended, interrupted, plan["duration_s"] + self.arrival_timeout_s, "The motion did not finish in time")
        if interrupted():
            # Stop brakes along the planned path; the caller gets the arm back at rest.
            self._wait(ended, lambda: False, self.arrival_timeout_s, "The motion did not brake to rest in time")
            return
        if self.row["plan_state"] != "done":
            raise ValueError(self.row["plan_state"])
        goal = positions[-1]
        self._wait(
            lambda: self._error(goal) <= self.planner.position_tolerance,
            interrupted,
            self.arrival_timeout_s,
            "The measured joints did not arrive at the end of the motion",
        )

    def move_joints(self, goal_rad, profile: str, interrupted: Callable[[], bool]) -> None:
        """Bring the arm to goal_rad by one planned, checked joint motion from where it is measured now.

        A fault is cleared first. ValueError when the path collides or the arm does not arrive.
        """
        self.resume()
        row = self.row
        self.execute(self.planner.plan_joints(row["command_rad"], goal_rad, profile, row["command_gripper_m"]),
                     interrupted)

    def stop(self) -> None:
        """Stop: a running plan brakes to rest along its path, and the pose and the grip are held."""
        if self.stopped is None:
            self.request("stop")

    def resume(self) -> None:
        """Clear a servo fault and continue from the measured joints."""
        self.request("resume")

    def _error(self, goal: np.ndarray) -> float:
        """Return the largest measured joint distance from goal."""
        return float(np.max(np.abs(np.asarray(self.row["measured_rad"]) - goal)))

    def _wait(
        self, done: Callable[[], bool], interrupted: Callable[[], bool], timeout_s: float, reason: str
    ) -> None:
        """Wait for done; an interruption stops the motion and returns, the timeout stops it and raises."""
        deadline = time.monotonic() + timeout_s
        while not done():
            if interrupted():
                self.stop()
                return
            self.require_running()
            if time.monotonic() > deadline:
                self.stop()
                raise ValueError(reason)
            time.sleep(WAIT_POLL_S)
