"""PiPER-X over CAN through the vendor SDK (pyAgxArm): the real arm behind the servo.

Inputs: joint commands in radians and gripper openings in metres with a force limit in newtons.
Outputs: measured joints, velocities, torques and gripper state with their CAN receive time on the host
monotonic clock. Starting claims the CAN interface for this process, refuses while another program has
the interface open, requires live feedback in CAN control mode (after drag teaching that the operator ended
on the arm, it switches the arm to CAN control at speed 0), enables the motors at their measured pose
and selects MOVE J at the speed percentage of `config/robot.yaml` `driver`. Feedback carries the faults the joint
drivers and the gripper report. Leaving neither disables the motors nor opens the gripper.
"""

import time
from typing import IO

import numpy as np

from src.robot.arm import ArmState, JointBlock
from src.robot.can_link import claim_can, require_exclusive
from src.utils.config import load

CAN_CONTROL_MODE = 1  # `ctrl_mode` of the arm status when it accepts CAN commands.
TEACHING_MODE = 2  # `ctrl_mode` during drag teaching and after it until a control-mode frame arrives.
TEACHING_ENDED = 2  # `teach_status` once the operator has ended drag teaching on the arm.
MODE_NAMES = {0: "standby", 2: "drag teaching", 6: "linkage teaching input"}
# Status bits of the joint drivers and the gripper that are faults (SDK foc_status names); a joint driver
# that reports itself disabled is one too. The gripper's sensor and zeroing bits are not faults.
JOINT_FAULTS = ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
                "collision_status", "driver_error_status", "stall_status")
GRIPPER_FAULTS = ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
                  "driver_error_status")


class AgxArm:
    """Own the SDK connection of one arm; `read` and `send` are the servo's hardware boundary."""

    def __init__(self, interface: str):
        from pyAgxArm import AgxArmFactory, create_agx_arm_config

        settings = load("robot")["driver"]
        self.writer_lock: IO[str] = claim_can(interface)
        # A program that uses the vendor SDK directly takes no writer lock; the kernel still lists its socket.
        require_exclusive(interface)
        self.arm = AgxArmFactory.create_arm(
            create_agx_arm_config(robot="piper_x", comm="can", channel=interface)
        )
        self.arm.connect()
        self.gripper = self.arm.init_effector(self.arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
        status = self._status()
        mode = int(status.ctrl_mode)
        if mode == TEACHING_MODE and int(status.teach_status) == TEACHING_ENDED:
            # The firmware reports teaching until it receives a control-mode frame (found by Quest 3
            # teleoperation): send it at speed 0, so nothing moves before the measured pose is commanded.
            self.arm.set_speed_percent(0)
            self.arm.set_motion_mode("j")
            deadline = time.monotonic() + settings["mode_switch_s"]
            while mode == TEACHING_MODE and time.monotonic() < deadline:
                time.sleep(0.1)
                mode = int(self._status().ctrl_mode)
        if mode not in (0, CAN_CONTROL_MODE):
            raise RuntimeError(
                f"The arm is in {MODE_NAMES.get(mode, mode)} mode; leave it on the arm, then retry"
            )
        deadline = time.monotonic() + settings["enable_timeout_s"]
        while not self.arm.enable():
            if time.monotonic() > deadline:
                raise RuntimeError("The arm motors did not report enabled in time; nothing was commanded")
            time.sleep(0.2)
        self.arm.set_speed_percent(settings["speed_percent"])
        self.arm.set_motion_mode("j")

    def _status(self):
        """Return the arm's live status message (control mode, teaching status)."""
        deadline = time.monotonic() + load("robot")["driver"]["status_wait_s"]
        while time.monotonic() < deadline:
            status = self.arm.get_arm_status()
            if status is not None and status.timestamp > 0:
                return status.msg
            time.sleep(0.02)
        raise RuntimeError("No live arm status received; check arm power and CAN wiring")

    def read(self) -> ArmState:
        """Return the latest joint, motor and gripper feedback stamped with its oldest receive time, and
        the faults the joint drivers and the gripper report."""
        joints = self.arm.get_joint_angles()
        motors = [self.arm.get_motor_states(index) for index in range(1, 7)]
        drivers = [self.arm.get_driver_states(index) for index in range(1, 7)]
        gripper = self.gripper.get_gripper_status()
        if joints is None or gripper is None or any(state is None for state in (*motors, *drivers)):
            raise RuntimeError("The arm has not reported joint, motor, driver and gripper feedback yet")
        faults = []
        blocked = False
        for index, driver in enumerate(drivers, 1):
            status = driver.msg.foc_status
            faults.extend(f"J{index} {name}" for name in JOINT_FAULTS if getattr(status, name))
            blocked |= status.stall_status or status.collision_status
        faults += [f"J{index} driver disabled" for index, driver in enumerate(drivers, 1)
                   if not driver.msg.foc_status.driver_enable_status]
        faults += [f"gripper {name}" for name in GRIPPER_FAULTS if getattr(gripper.msg.foc_status, name)]
        fault = ", ".join(faults)
        # SDK stamps are Unix seconds of the CAN frame; the servo compares against the monotonic clock.
        offset = time.monotonic() - time.time()
        stamp = min(joints.timestamp, gripper.timestamp, *(motor.timestamp for motor in motors)) + offset
        return ArmState(
            np.asarray(joints.msg, float),
            abs(float(gripper.msg.value)),
            stamp,
            np.array([motor.msg.velocity for motor in motors], float),
            np.array([motor.msg.torque for motor in motors], float),
            float(gripper.msg.force),
            bool(gripper.msg.foc_status.driver_enable_status),
            JointBlock(fault) if blocked else fault or None,
        )

    def send(self, joints_rad: np.ndarray, gripper_m: float, gripper_force_n: float) -> None:
        """Send one MOVE J joint command and one gripper command."""
        self.arm.move_j([float(value) for value in joints_rad])
        self.gripper.move_gripper_m(value=float(gripper_m), force=float(gripper_force_n))
