"""Kinematic chain of the calibrated TCP model and bounded inverse kinematics for streamed targets.

Inputs: raw encoder joints in radians and a TCP target as a 4x4 `base_link` transform (metres).
Outputs: the TCP transform, the 6x6 geometric Jacobian in the base frame (translation metres/radian,
rotation radians/radian) and a joint solution inside the URDF limits. The station chain is the vendor
URDF with the configured joint-origin offsets and TCP offset, the same model as
`src.utils.robot_model.tcp_kinematics`.
"""

import time

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.spatial.transform import Rotation

from src.utils.config import load
from src.utils.robot_model import urdf_chain, joint_position_limits, load_calibration


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return the 3x3 rotation about a unit axis by angle (Rodrigues)."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class Chain:
    """Six revolute joints with fixed origins, origin offsets, a tool transform and position limits."""

    def __init__(
        self,
        origins: list[np.ndarray],
        axes: list[np.ndarray],
        offsets_rad: np.ndarray,
        tool: np.ndarray,
        limits_rad: np.ndarray,
    ):
        self.origins = [np.asarray(origin, float) for origin in origins]
        self.axes = [np.asarray(axis, float) / np.linalg.norm(axis) for axis in axes]
        self.offsets_rad = np.asarray(offsets_rad, float)
        self.tool = np.asarray(tool, float)
        self.lower, self.upper = np.asarray(limits_rad, float).T

    @classmethod
    def station(cls) -> "Chain":
        """Return the calibrated chain of the station from base_link to the configured TCP."""
        chain = urdf_chain()
        offset = load("robot")["tcp_offset"]
        tool = np.eye(4)
        tool[:3, 3] = offset[:3]
        tool[:3, :3] = Rotation.from_euler("xyz", offset[3:6]).as_matrix()
        return cls(
            [origin for origin, _ in chain],
            [axis for _, axis in chain],
            np.asarray(load_calibration()["applied_offsets_rad"]),
            tool,
            np.array(joint_position_limits()),
        )

    def fk_jacobian(self, joints_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the TCP transform and the 6x6 geometric Jacobian in the base frame."""
        transform = np.eye(4)
        pivots, axes = [], []
        for origin, axis, angle, offset in zip(self.origins, self.axes, joints_rad, self.offsets_rad):
            transform = transform @ origin
            pivots.append(transform[:3, 3].copy())
            axes.append(transform[:3, :3] @ axis)
            rotation = np.eye(4)
            rotation[:3, :3] = _axis_rotation(axis, angle + offset)
            transform = transform @ rotation
        transform = transform @ self.tool
        jacobian = np.zeros((6, 6))
        for index, (pivot, axis) in enumerate(zip(pivots, axes)):
            jacobian[:3, index] = np.cross(axis, transform[:3, 3] - pivot)
            jacobian[3:, index] = axis
        return transform, jacobian

    def fk(self, joints_rad: np.ndarray) -> np.ndarray:
        """Return the 4x4 base_link-to-TCP transform."""
        return self.fk_jacobian(joints_rad)[0]

    def solve(
        self,
        target: np.ndarray,
        seed_rad: np.ndarray,
        *,
        rotation_weight: float,
        max_evaluations: int,
        regularization: float = 0.0,
        deadline_s: float | None = None,
    ) -> OptimizeResult:
        """Fit joints inside the limits to a TCP target, starting from and regularized toward the seed.

        Residuals are position error in metres, rotation-vector error in radians times `rotation_weight`
        and joint distance from the seed times `regularization`. Raises TimeoutError once
        `time.perf_counter()` passes `deadline_s`.
        """
        seed = np.clip(np.asarray(seed_rad, float), self.lower, self.upper)
        target_position, target_rotation = target[:3, 3], target[:3, :3]

        def expired() -> None:
            """Stop a solve that used its time budget."""
            if deadline_s is not None and time.perf_counter() >= deadline_s:
                raise TimeoutError("IK time budget exceeded")

        def residual(joints: np.ndarray) -> np.ndarray:
            """Stack the weighted position, rotation and regularization errors."""
            expired()
            current = self.fk(joints)
            rotation = Rotation.from_matrix(target_rotation.T @ current[:3, :3]).as_rotvec() * rotation_weight
            terms = [current[:3, 3] - target_position, rotation]
            if regularization > 0:
                terms.append((joints - seed) * regularization)
            return np.concatenate(terms)

        def jacobian(joints: np.ndarray) -> np.ndarray:
            """Differentiate the residual, mapping angular velocity to the rotation-vector error."""
            expired()
            current, geometric = self.fk_jacobian(joints)
            phi = Rotation.from_matrix(target_rotation.T @ current[:3, :3]).as_rotvec()
            theta = np.linalg.norm(phi)
            x, y, z = phi
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            coefficient = (
                1 / 12 if theta < 1e-5 else (1 - 0.5 * theta / np.tan(0.5 * theta)) / (theta * theta)
            )
            inverse_left = np.eye(3) - 0.5 * cross + coefficient * cross @ cross
            rows = [geometric[:3], inverse_left @ target_rotation.T @ geometric[3:] * rotation_weight]
            if regularization > 0:
                rows.append(np.eye(6) * regularization)
            return np.vstack(rows)

        return least_squares(
            residual,
            seed,
            bounds=(self.lower, self.upper),
            jac=jacobian,
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
            max_nfev=max_evaluations,
        )
