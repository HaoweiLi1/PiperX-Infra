"""Map a Quest controller pose to a TCP pose target, relative to where the grip started.

While the grip is held, the controller's displacement from its pose at the anchor is scaled and added
to the TCP pose at the anchor, and the controller's relative rotation is applied in the robot frame.
Releasing the grip re-anchors, so the operator can reposition the hand. Poses are 4x4 `base_link`
transforms in metres; controller positions are WebXR local-floor metres with quaternions (x, y, z, w).
Robot frame: +X forward, +Y left, +Z up. WebXR frame: +X right, +Y up, -Z forward.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

# Rows are the robot axes written in WebXR axes after the yaw alignment: x = -z, y = -x, z = +y.
VR_TO_ROBOT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
HAND_SPEED_TIME_S = 0.06  # Time constant of the hand-speed estimate that drives the filter, seconds.


def pose_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return the translation (m) and rotation (rad) between two poses."""
    return (
        float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
        float(Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).magnitude()),
    )


def blend_pose(current: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    """Move a fraction alpha from current to target: straight translation, shortest rotation."""
    pose = current.copy()
    rotation = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
    pose[:3, 3] += alpha * (target[:3, 3] - current[:3, 3])
    pose[:3, :3] = Rotation.from_rotvec(alpha * rotation).as_matrix() @ current[:3, :3]
    return pose


def limit_pose_step(
    current: np.ndarray, target: np.ndarray, max_step_m: float, max_step_rad: float
) -> np.ndarray:
    """Move from current toward target by at most one translation step and one rotation step."""
    linear, angular = pose_distance(current, target)
    pose = current.copy()
    pose[:3, 3] += min(1.0, max_step_m / max(linear, 1e-12)) * (target[:3, 3] - current[:3, 3])
    rotation = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
    pose[:3, :3] = (
        Rotation.from_rotvec(rotation * min(1.0, max_step_rad / max(angular, 1e-12))).as_matrix()
        @ current[:3, :3]
    )
    return pose


class ControllerMapper:
    """Hold the anchor of one relative-motion segment and filter the mapped TCP target."""

    def __init__(self, settings: dict, home: np.ndarray, period_s: float):
        self.scale = settings["scale"]
        self.rotation_scale = settings["rotation_scale"]
        self.max_linear_speed = settings["max_linear_speed_m_s"]
        self.max_angular_speed = math.radians(settings["max_angular_speed_deg_s"])
        self.deadband_m = settings["deadband_m"]
        self.deadband_rad = math.radians(settings["deadband_deg"])
        self.period_s = period_s
        self.vr_yaw_rad = 0.0
        self.anchor_position: np.ndarray | None = None
        self.anchor_quaternion: np.ndarray | None = None
        self.pose_origin = home
        self.current_target = home
        self._accepted = home
        self._filtered = home
        self._previous_hand = np.zeros(3)
        self._hand_speed = 0.0

    def calibrate_frame_from_headset(self, quaternion: np.ndarray) -> bool:
        """Take the headset's horizontal forward as robot +X; refuse when the operator looks up or down."""
        forward = Rotation.from_quat(quaternion).apply([0.0, 0.0, -1.0])
        horizontal = np.array([forward[0], 0.0, forward[2]])
        norm = np.linalg.norm(horizontal)
        if norm < 0.2:
            return False
        horizontal /= norm
        self.vr_yaw_rad = math.atan2(horizontal[2], horizontal[0]) + math.pi / 2
        return True

    def anchor(self, position: np.ndarray, quaternion: np.ndarray, pose_origin: np.ndarray) -> None:
        """Start a new relative-motion segment at the current controller pose and TCP pose."""
        self.anchor_position = np.asarray(position, float).copy()
        self.anchor_quaternion = np.asarray(quaternion, float).copy()
        self.pose_origin = self.current_target = self._accepted = self._filtered = pose_origin
        self._previous_hand = self.anchor_position.copy()
        self._hand_speed = 0.0

    def reset(self, pose: np.ndarray) -> None:
        """Forget the controller anchor and rest at this TCP pose; the next map anchors again."""
        self.anchor_position = self.anchor_quaternion = None
        self.pose_origin = self.current_target = pose

    def map(self, position: np.ndarray, quaternion: np.ndarray, dt: float) -> np.ndarray:
        """Return the filtered, speed-limited TCP target for the current controller pose."""
        if self.anchor_position is None or self.anchor_quaternion is None:
            self.anchor(position, quaternion, self.pose_origin)
        assert self.anchor_position is not None and self.anchor_quaternion is not None
        dt = min(max(dt, 1e-4), 2 * self.period_s)
        position = np.asarray(position, float)
        speed = float(np.linalg.norm(position - self._previous_hand)) / dt
        self._hand_speed += (1 - math.exp(-dt / HAND_SPEED_TIME_S)) * (speed - self._hand_speed)
        self._previous_hand = position.copy()
        yaw = Rotation.from_euler("y", self.vr_yaw_rad)
        raw = self.pose_origin.copy()
        raw[:3, 3] += VR_TO_ROBOT @ yaw.apply(position - self.anchor_position) * self.scale
        relative = (
            yaw
            * (Rotation.from_quat(quaternion) * Rotation.from_quat(self.anchor_quaternion).inv())
            * yaw.inv()
        )
        robot_relative = Rotation.from_matrix(VR_TO_ROBOT @ relative.as_matrix() @ VR_TO_ROBOT.T)
        robot_relative = Rotation.from_rotvec(robot_relative.as_rotvec() * self.rotation_scale)
        raw[:3, :3] = robot_relative.as_matrix() @ self.pose_origin[:3, :3]
        # The deadband applies to input changes, never to the already rate-limited step.
        linear, angular = pose_distance(self._accepted, raw)
        accepted = self._accepted.copy()
        if linear >= self.deadband_m:
            accepted[:3, 3] = raw[:3, 3]
        if angular >= self.deadband_rad:
            accepted[:3, :3] = raw[:3, :3]
        self._accepted = accepted
        # Speed-adaptive low-pass: stable at rest and responsive during travel.
        cutoff_hz = 1.8 + 18.0 * self._hand_speed
        alpha = 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff_hz * dt))
        self._filtered = blend_pose(self._filtered, self._accepted, alpha)
        self.current_target = limit_pose_step(
            self.current_target, self._filtered, self.max_linear_speed * dt, self.max_angular_speed * dt
        )
        return self.current_target

    def frames_in_vr(self, flange_rotation: np.ndarray) -> tuple[list[float], list[float]]:
        """Return the robot base frame and a robot-frame rotation as WebXR quaternions (x, y, z, w)."""
        robot_in_vr = Rotation.from_euler("y", self.vr_yaw_rad).inv() * Rotation.from_matrix(VR_TO_ROBOT.T)
        return robot_in_vr.as_quat().tolist(), (
            robot_in_vr * Rotation.from_matrix(flange_rotation)
        ).as_quat().tolist()
