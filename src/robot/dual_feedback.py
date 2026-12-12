"""Read both arms' CAN feedback streams without sending commands; SI units and monotonic time.

The follower is the arm with the gripper that programs command, the leader the arm an operator moves by hand
(config/robot.yaml `can`). Outputs are the follower's measured state with the leader's under `leader`, or the
leader's alone.
"""

import math
import select
import socket
import struct
import time

from pyAgxArm.api.constants import ROBOT_JOINT_TORQUE_B, ROBOT_JOINT_TORQUE_C, ROBOT_JOINT_TORQUE_K

from src.utils.config import load

FOLLOWER, LEADER = load("robot")["can"]["arm"], load("robot")["can"]["leader"]
JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
MOTOR_IDS = tuple(range(0x251, 0x257))
GRIPPER_ID = 0x2A8
IDS = JOINT_IDS + MOTOR_IDS + (GRIPPER_ID,)
# The leader may have no gripper, so only the follower's gripper frame is required.
NEEDED = {FOLLOWER: IDS, LEADER: JOINT_IDS + MOTOR_IDS}
TORQUE = tuple(a * b * c for a, b, c in zip(ROBOT_JOINT_TORQUE_K['piper_x'],
                                             ROBOT_JOINT_TORQUE_B['piper_x'],
                                             ROBOT_JOINT_TORQUE_C['piper_x']))
WAIT_S = 0.1  # A read waits this long for missing or stale frames, seconds.


class DualFeedback:
    """Read distinct live feedback frames from the follower and leader buses."""

    def __init__(self, max_age_s: float):
        self.max_age_s = max_age_s
        self.frames = {FOLLOWER: {}, LEADER: {}}
        self.socket = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.socket.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                               b''.join(struct.pack('=II', i, 0xC00007FF) for i in IDS))
        self.socket.setsockopt(socket.SOL_SOCKET, 35, 1)
        self.socket.bind(('',))
        self.socket.setblocking(False)

    def close(self):
        """Close the passive CAN listener."""
        self.socket.close()

    def read(self) -> dict:
        """Return a fresh two-arm snapshot, or an unavailable state with the missing source."""
        self._receive((FOLLOWER, LEADER))
        arms = {interface: self._arm(interface) for interface in (FOLLOWER, LEADER)}
        for interface, arm in arms.items():
            if arm is None:
                return self._missing(interface)
        follower, leader = arms[FOLLOWER], arms[LEADER]
        return dict(follower, source='dual_can', available=True, fresh=True,
                    gripper_fresh=follower.get('gripper_opening_m') is not None,
                    age_s=time.monotonic() - follower['received_monotonic_s'], leader=leader)

    def read_leader(self) -> dict:
        """Return the leader's fresh state, or an unavailable state when its feedback is missing."""
        self._receive((LEADER,))
        arm = self._arm(LEADER)
        return self._missing(LEADER) if arm is None else dict(arm, fresh=True)

    def _missing(self, interface: str) -> dict:
        """Return the unavailable state that names the silent interface."""
        return dict(source='dual_can', available=False, fresh=False,
                    error=f'{interface}: missing or stale joint, motor or gripper feedback')

    def _stale(self, interface: str) -> bool:
        """Return whether a frame the arm must report is missing or older than max_age_s."""
        frames, now = self.frames[interface], time.time()
        return any(i not in frames or not 0 <= now - frames[i][0] < self.max_age_s for i in NEEDED[interface])

    def _receive(self, interfaces: tuple[str, ...]) -> None:
        """Take every waiting frame; wait up to WAIT_S for the frames these arms must report."""
        deadline = time.monotonic() + WAIT_S
        while select.select([self.socket], [], [], 0)[0] or (
            any(self._stale(interface) for interface in interfaces)
            and time.monotonic() < deadline and select.select([self.socket], [], [], 0.01)[0]
        ):
            frame, ancillary, _, address = self.socket.recvmsg(16, 64)
            if address[0] not in self.frames:
                continue
            can_id, length, payload = struct.unpack('=IB3x8s', frame)
            stamp = next((struct.unpack('@ll', value) for level, kind, value in ancillary
                          if level == socket.SOL_SOCKET and kind == 35), None)
            if length == 8 and can_id in IDS and stamp is not None:
                self.frames[address[0]][can_id] = (stamp[0] + stamp[1] * 1e-9, payload)

    def _arm(self, interface: str) -> dict | None:
        """Return one arm's state decoded from its latest frames; None when one is missing or stale."""
        if self._stale(interface):
            return None
        frames, now = self.frames[interface], time.time()
        joints = [math.radians(x / 1000) for i in JOINT_IDS for x in struct.unpack('>ii', frames[i][1])]
        velocities, currents = zip(*(struct.unpack_from('>hh', frames[i][1]) for i in MOTOR_IDS))
        stamp = min(frames[i][0] for i in NEEDED[interface]) + time.monotonic() - now
        arm = dict(interface=interface, received_monotonic_s=stamp, joint_positions_rad=joints,
                   joint_velocities_rad_s=[v / 1000 for v in velocities],
                   joint_efforts_nm=[c / 1000 * scale for c, scale in zip(currents, TORQUE)])
        # A leader without a gripper sends an all-zero gripper frame, which is not a closed jaw.
        if (GRIPPER_ID in frames and 0 <= now - frames[GRIPPER_ID][0] < self.max_age_s
                and not (interface == LEADER and frames[GRIPPER_ID][1] == bytes(8))):
            value, force, status, mode = struct.unpack('>ihBB', frames[GRIPPER_ID][1])
            arm.update(gripper_opening_m=abs(value) / 1e6 if mode == 0 else None,
                       gripper_force_n=force / 1000, gripper_enabled=bool(status & 0x40),
                       gripper_mode='width' if mode == 0 else 'angle')
        return arm
