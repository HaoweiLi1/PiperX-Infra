"""Quest controllers to joint targets: the D-R2 teleoperation controller.

Controls (the right hand drives the arm):
  right grip (hold)   the arm follows the controller only while held; releasing re-anchors
  right trigger       progressive gripper closure; release opens
  right A / B         grasp posture: pitch down without extra roll / horizontal with side jaws
  left trigger (hold) advance along the gripper approach axis
  left stick click    hold the gripper closed; click again to release
  left X              behind the base, looking forward: align robot +X with the headset heading
  left Y              slow move to the home pose; right B or a lost right controller cancels it
  left grip           reported as the event `left_grip` (task boundary marker)

Each control tick takes the servo's current command and the controller states and returns the joint
target, the gripper target and whether the command must stop where it is first. Speed and acceleration
limits are the servo's; this module only decides targets. Joints are radians, gripper openings metres,
poses 4x4 `base_link` transforms of the TCP in metres, times seconds.
"""

from dataclasses import dataclass
import math
import queue
import time

import numpy as np

from src.robot.arm import Action, waypoint
from src.robot.ik import Chain
from src.teleop.grasp_assist import GraspAssist
from src.teleop.mapping import ControllerMapper, blend_pose, pose_distance
from src.teleop.vr_server import ControllerState, VRServer

FOLLOW_EPSILON_M = 1e-7  # A target closer than this to the last sent pose needs no new solve, metres.
FOLLOW_EPSILON_RAD = math.radians(1e-4)  # The same for rotation, radians.
GRIPPER_SETTLED_M = 5e-5  # The gripper target stops moving this close to the trigger position, metres.
HOLD_TRIGGER = 0.9  # Trigger travel above which fine closing is skipped.
HALF_STEP_SHARE = 0.4  # A refused solve is retried for half the motion if it used less than this share of the period.


@dataclass
class TeleopStep:
    """One tick's decision for the servo and the flags shown to the operator."""

    joints_rad: np.ndarray | None  # Joint target; None keeps the joints at the current command.
    gripper_m: float  # Gripper opening target.
    freeze: bool  # Stop the command where it is before following the target.
    events: set[str]  # Left for the program: rising edges "left_x", "left_grip", and "home_cancelled".
    tracking: bool  # Right controller pose received.
    deadman: bool
    ik_ok: bool
    homing: bool = False
    home_reached: bool = False  # True only on the tick the home pose is reached.


class QuestTeleop:
    """Keep the anchor, grasp, gripper and homing state between control ticks."""

    def __init__(
        self,
        settings: dict,
        chain: Chain,
        period_s: float,
        max_joint_speed: float,
        max_joint_acceleration: float,
    ):
        self.settings = settings
        self.chain = chain
        self.period_s = period_s
        self.max_joint_speed, self.max_joint_acceleration = max_joint_speed, max_joint_acceleration
        self.home_joints = np.deg2rad(np.asarray(settings["home"]["joints_deg"], float))
        self.home_pose = chain.fk(self.home_joints)
        self.mapper = ControllerMapper(settings["mapping"], self.home_pose)
        self.grasp = GraspAssist()
        self.joint_target: np.ndarray | None = None
        self.last_sent_pose = self.home_pose
        self.homing = False
        self.ik_ok = True
        self.ik_failure_kind = ""
        self.ik_failure_reason = ""
        self.ik_solve_s = 0.0
        self._gripper_velocity = 0.0
        self.gripper_hold = False
        self._buttons_previous = {"left_stick"}  # Require one observed release before the first toggle.
        self.advancing = False
        self._advance_origin = self.home_pose
        self._advance_distance_m = 0.0
        self._advance_tracking_lost = False
        self._tracking_interrupted = False
        self.needs_release = True
        self.input_message = "Release right grip and left trigger before starting."
        self.frame_calibrated = False
        self.calibration_message = "Stand behind the base, look forward, release grip and press left X."

    def start_home(self) -> None:
        """Begin the slow move to the home pose and drop any grasp posture."""
        self.grasp = GraspAssist()
        self.advancing = False
        self.homing = True
        self.joint_target = None

    def step(
        self,
        command_rad: np.ndarray,
        gripper_m: float,
        measured_rad: np.ndarray,
        left: ControllerState | None,
        right: ControllerState | None,
        head_quaternion: np.ndarray | None,
        dt: float,
    ) -> TeleopStep:
        """Decide this tick's joint and gripper targets from the controllers and the current command."""
        settings = self.settings
        command = np.asarray(command_rad, float)
        dt = min(max(dt, 1e-4), 2 * self.period_s)
        if self.joint_target is None and not self.homing:
            self._hold_at(command)
            self.mapper.reset(self.last_sent_pose)
        events = self._button_events(left, right)
        threshold = settings["gripper"]["trigger_threshold"]
        grip_pressed = right is not None and right.squeeze
        advance_pressed = left is not None and left.trigger >= threshold
        if self.advancing and left is None:
            self._advance_tracking_lost = True
        elif left is not None and not advance_pressed:
            self._advance_tracking_lost = False

        def hold(gripper: float, *, deadman=False, ik_ok=True) -> TeleopStep:
            return TeleopStep(None, gripper, True, events, right is not None, deadman, ik_ok)

        # A held enable resumes from fresh poses, without carrying lost hand displacement.
        tracking_missing = right is None or (self._advance_tracking_lost and left is None)
        recovered = self._tracking_interrupted and not tracking_missing
        self._tracking_interrupted = tracking_missing
        if recovered:
            self._advance_tracking_lost = False
            self.needs_release = False
            self.input_message = ""
            self.advancing = False
            self.ik_ok = True
            self._gripper_velocity = 0.0
            # Held A/B/Y/stick buttons are not new actions after a missing packet.
            events.clear()
            if not self.homing:
                self._anchor(command, right)
                return hold(gripper_m)

        if "left_x" in events:
            if grip_pressed or advance_pressed or self.homing:
                self.calibration_message = "Release motion inputs and finish homing before aligning."
            elif right is None or head_quaternion is None:
                self.calibration_message = (
                    "Headset or controller pose missing. Refresh the page and start tracking."
                )
            elif self.mapper.calibrate_frame_from_headset(head_quaternion):
                self.frame_calibrated = True
                self.calibration_message = "Aligned: X forward, Y left, Z up. Hold right grip to move."
            else:
                self.calibration_message = "Look forward along robot +X, not straight up or down."

        if tracking_missing:
            self.needs_release = True
            self.input_message = "Tracking interrupted. Holding; held enable resumes when tracking returns."
        elif not grip_pressed and not advance_pressed:
            self.needs_release = False
            self.input_message = ""
        enabled = self.frame_calibrated and not self.needs_release
        deadman = enabled and (grip_pressed or advance_pressed)

        if "left_y" in events:
            events.remove("left_y")
            if right is not None and not self.homing:
                self.start_home()

        if self.homing and ("right_b" in events or right is None):
            # Without the right controller (also a silent headset) B could not cancel: the home motion ends, and
            # left Y starts it again. Observed on stale headset data: the home target kept advancing.
            self.homing = False
            self._hold_at(command)
            events.discard("right_b")
            events.add("home_cancelled")
            return hold(gripper_m)

        # A and B select grasp postures; they are consumed here and never reach the program.
        for button, mode in (("right_a", "vertical"), ("right_b", "parallel")):
            if button in events and enabled and not self.homing:
                self._anchor(command, right)
                self.grasp.select(mode, self.last_sent_pose, self.chain.tool[:3, :3])
                self.advancing = False
        events.difference_update({"right_a", "right_b"})

        if "left_stick" in events:
            events.remove("left_stick")
            self.gripper_hold = not self.gripper_hold and enabled and not self.homing

        gripper = gripper_m
        if enabled:
            gripper = self._soft_gripper(gripper_m, 1.0 if self.gripper_hold else right.trigger, dt)
        else:
            self._gripper_velocity = 0.0

        if self.homing:
            self.needs_release = True
            reached = self._home_step(np.asarray(measured_rad, float), dt)
            return TeleopStep(self.joint_target.copy(), gripper, False, events, True, deadman, True,
                              homing=self.homing, home_reached=reached)

        if not self.frame_calibrated:
            return hold(gripper_m, ik_ok=self.ik_ok)
        if not deadman:
            self.grasp.interrupt()
            self.advancing = False
            if right is None:
                self.joint_target = command.copy()
            else:
                # Clutch released: continue the next grip from the current command.
                self._anchor(command, right)
                if not grip_pressed:
                    self.ik_ok = True
            return hold(gripper, ik_ok=self.ik_ok)

        if not grip_pressed:
            self.grasp.interrupt()
        elif self.grasp.pending:
            self.ik_ok = self.grasp.plan(
                self.chain,
                command,
                adjustment_m=settings["grasp"]["adjustment_m"],
                max_linear_speed=self.mapper.max_linear_speed,
                max_angular_speed=self.mapper.max_angular_speed,
                max_joint_speed=self.max_joint_speed,
                max_joint_acceleration=self.max_joint_acceleration,
                max_evaluations=settings["ik"]["max_evaluations"],
                time_budget_s=settings["ik"]["time_budget_s"],
            )
            if not self.ik_ok:
                self.grasp.mode, self.grasp.rotation = "free", None
                self.ik_failure_reason, self.ik_failure_kind = self.grasp.message, "grasp_posture"
                return hold(gripper, deadman=True, ik_ok=False)
        if self.grasp.path is not None:
            joints = self.grasp.advance(dt)
            self._anchor(joints, right)
            self.advancing = False
            return TeleopStep(joints, gripper, False, events, True, True, True)

        freeze = False
        if advance_pressed or self.advancing:
            # Advance ignores hand tremor and cannot leave a queued translation after release.
            self.last_sent_pose = self.chain.fk(command)
            self.mapper.anchor(right.position, right.quaternion, self.last_sent_pose)
            if not advance_pressed:
                self.joint_target = command.copy()
                freeze = True
        if advance_pressed and not self.advancing:
            self._advance_origin = self.last_sent_pose.copy()
            self._advance_distance_m = 0.0
        self.advancing = advance_pressed
        if advance_pressed:
            target = self._advance_origin.copy()
            along = float((self.last_sent_pose[:3, 3] - target[:3, 3]) @ target[:3, 2])
            limit = self.mapper.max_linear_speed
            self._advance_distance_m = min(
                self._advance_distance_m + min(settings["grasp"]["advance_speed_m_s"], limit) * dt,
                along + limit * dt,
            )
            target[:3, 3] += target[:3, 2] * self._advance_distance_m
        else:
            target = self.mapper.map(right.position, right.quaternion, dt)
        linear, angular = pose_distance(target, self.last_sent_pose)
        if linear > FOLLOW_EPSILON_M or angular > FOLLOW_EPSILON_RAD:
            joints = self._solve(target, command)
            if (joints is None and self.ik_failure_kind == "pose_limit"
                    and self.ik_solve_s < HALF_STEP_SHARE * self.period_s):
                # Near a joint limit half of the requested motion is often still reachable.
                half = blend_pose(self.last_sent_pose, target, 0.5)
                joints = self._solve(half, command)
                if joints is not None:
                    target = half
            if joints is None:
                # Discard the unreachable displacement as a complete hand and robot anchor pair. Reach limits
                # do not latch the release interlock: moving back or sideways works without letting go.
                self._anchor(command, right)
                self.ik_ok = False
            else:
                self.joint_target = joints
                self.last_sent_pose = target
                self.ik_ok = True
        if not self.ik_ok:
            return hold(gripper, deadman=True, ik_ok=False)
        return TeleopStep(self.joint_target.copy(), gripper, freeze, events, True, True, True)

    def flange_rotation(self, joints_rad: np.ndarray) -> np.ndarray:
        """Return the flange (link6) rotation in `base_link` for the headset's gripper axes."""
        return self.chain.fk(joints_rad)[:3, :3] @ self.chain.tool[:3, :3].T

    def home_remaining_rad(self, measured_rad: np.ndarray) -> float:
        """Return the largest joint distance from the home pose."""
        return float(np.max(np.abs(self.home_joints - np.asarray(measured_rad, float))))

    def _hold_at(self, command: np.ndarray) -> None:
        """Make the current command the joint target and the pose the next motion continues from."""
        self.joint_target = command.copy()
        self.last_sent_pose = self.chain.fk(command)

    def _anchor(self, joints: np.ndarray, right: ControllerState) -> None:
        """Reset the joint and controller references to the same instant."""
        self._hold_at(joints)
        self.mapper.anchor(right.position, right.quaternion, self.last_sent_pose)

    def _solve(self, target: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
        """Solve one continuous local IK step inside the tolerances and the time budget, else None."""
        settings = self.settings["ik"]
        started = time.perf_counter()
        self.ik_failure_kind = self.ik_failure_reason = ""
        try:
            result = self.chain.solve(
                target,
                seed,
                rotation_weight=settings["rotation_weight"],
                max_evaluations=settings["max_evaluations"],
                regularization=settings["regularization"],
                deadline_s=started + settings["time_budget_s"],
            )
            # The solver already returned the position and weighted rotation residuals.
            rotation_limit = math.radians(settings["rotation_tolerance_deg"]) * settings["rotation_weight"]
            if (np.linalg.norm(result.fun[:3]) <= settings["position_tolerance_m"]
                    and np.linalg.norm(result.fun[3:6]) <= rotation_limit):
                return result.x
            self.ik_failure_kind = "iteration_limit" if result.status == 0 else "pose_limit"
            self.ik_failure_reason = "Movement limited. Move back or sideways to continue."
        except TimeoutError:
            self.ik_failure_kind = "time_budget"
            self.ik_failure_reason = "Solver busy; holding position. Move gently to continue."
        finally:
            self.ik_solve_s = time.perf_counter() - started
        return None

    def _soft_gripper(self, current_m: float, trigger: float, dt: float) -> float:
        """Return the next gripper target: partial trigger, partial closure, with bounded acceleration."""
        settings = self.settings["gripper"]
        trigger = min(max(trigger, 0.0), 1.0)
        fraction = trigger * trigger * (3 - 2 * trigger)
        target = settings["open_m"] + fraction * (settings["close_m"] - settings["open_m"])
        delta = target - current_m
        acceleration = settings["acceleration_m_s2"]
        speed = settings["open_speed_m_s"] if delta > 0 else settings["close_speed_m_s"]
        if delta < 0 and current_m < settings["fine_below_m"] and trigger < HOLD_TRIGGER:
            speed = min(speed, settings["fine_close_speed_m_s"])
        stopping = (
            2
            * acceleration
            * abs(delta)
            / (math.sqrt((acceleration * dt) ** 2 + 2 * acceleration * abs(delta)) + acceleration * dt)
        )
        desired = math.copysign(min(speed, stopping), delta) if abs(delta) > GRIPPER_SETTLED_M else 0.0
        self._gripper_velocity += min(
            max(desired - self._gripper_velocity, -acceleration * dt), acceleration * dt
        )
        return min(max(current_m + self._gripper_velocity * dt, settings["close_m"]), settings["open_m"])

    def _home_step(self, measured: np.ndarray, dt: float) -> bool:
        """Step the home target at the homing speed; return True once the measured joints reach home."""
        settings = self.settings["home"]
        reached = self.home_remaining_rad(measured) <= math.radians(settings["reached_tolerance_deg"])
        if reached:
            self.homing = False
            self.joint_target = self.home_joints.copy()
        else:
            previous = measured if self.joint_target is None else self.joint_target
            step = math.radians(settings["max_joint_speed_deg_s"]) * dt
            self.joint_target = previous + np.clip(self.home_joints - previous, -step, step)
        self.last_sent_pose = self.home_pose
        self.mapper.reset(self.home_pose)
        return reached

    def _button_events(self, left: ControllerState | None, right: ControllerState | None) -> set[str]:
        """Return the buttons that went down since the last tick."""
        # A missing left pose cannot release a held button and create a second recording or home event.
        if left is None:
            current = self._buttons_previous - {"right_a", "right_b"}
        else:
            # Some WebXR runtimes report x/y as b/a.
            down = {"left_x": left.pressed("x") or left.pressed("b"),
                    "left_y": left.pressed("y") or left.pressed("a"),
                    "left_grip": left.squeeze, "left_stick": left.pressed("thumbstick")}
            current = {name for name, pressed in down.items() if pressed}
        if right is not None:
            current.update(f"right_{key}" for key in ("a", "b") if right.pressed(key))
        events = current - self._buttons_previous
        self._buttons_previous = current
        return events


class QuestPolicy:
    """Let the controller decide one waypoint per period from the headset; a `src.robot.arm.Policy`."""

    def __init__(self, teleop: QuestTeleop, vr: VRServer):
        self.teleop, self.vr = teleop, vr
        self.period_s = teleop.period_s
        self.timeout_s = teleop.settings["headset"]["timeout_s"]
        self.events: queue.Queue[str] = queue.Queue()
        self.step: TeleopStep | None = None  # The last decision, for the operator's status.
        self._last_s: float | None = None

    def act(self, state: dict, now_s: float) -> Action:
        """Read the headset and the arm's state and let the controller decide."""
        elapsed = self.period_s if self._last_s is None else now_s - self._last_s
        self._last_s = now_s
        left, right, head_quaternion, age = self.vr.latest()
        if age > self.timeout_s:
            left = right = head_quaternion = None  # Stale headset data holds the arm.
        command = np.asarray(state["command_rad"])
        if self.teleop.homing and state["hold"] is not None:
            # A home target that kept advancing while the servo held was chased at 140 deg/s after a 1 s hold.
            self.teleop.joint_target = command
        step = self.teleop.step(
            command, state["command_gripper_m"], np.asarray(state["measured_rad"]),
            left, right, head_quaternion, elapsed,
        )
        previous, self.step = self.step, step
        for name in step.events:
            self.events.put(name)
        if step.home_reached:
            self.events.put("home_reached")
        if step.deadman and (previous is None or not previous.deadman):
            self.vr.haptic("right", 0.25, 30)
        if not step.ik_ok and (previous is None or previous.ik_ok):
            self.vr.haptic("right", 0.8, 120)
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
