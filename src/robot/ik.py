"""Kinematic chain of the calibrated TCP model and bounded inverse kinematics for streamed targets.

Inputs: raw encoder joints in radians and a TCP target as a 4x4 `base_link` transform (metres).
Outputs: the TCP transform, the 6x6 geometric Jacobian in the base frame (translation metres/radian,
rotation radians/radian) and a joint solution inside the URDF limits. The station chain is the vendor
URDF with the configured joint-origin offsets and TCP offset, shared with collision checking and rendering.
"""

import threading
import time
from functools import cache

import mujoco
import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.spatial.transform import Rotation

from src.robot.arm import JOINTS
from src.robot.model import arm_xml, joint_position_limits, load_calibration


@cache
def _kinematic_model() -> mujoco.MjModel:
    # Apply encoder offsets at evaluation time so a calibration fit can vary them without rebuilding the model.
    return mujoco.MjModel.from_xml_string(arm_xml(calibrated=False))


class _Workspace(threading.local):
    # The Quest status page and control loop query the same chain on different threads.
    def __init__(self, model: mujoco.MjModel):
        self.data = mujoco.MjData(model)


class Chain:
    """One solver's workspace for the station TCP. The compiled model is shared, the joint state is local."""

    def __init__(self, model: mujoco.MjModel):
        self.model, self.workspace = model, _Workspace(model)
        self.offsets_rad = np.array(load_calibration()["applied_offsets_rad"])
        self.lower, self.upper = np.array(joint_position_limits()).T
        self.joints = [model.joint(name).qposadr[0] for name in JOINTS]
        self.dofs = [model.joint(name).dofadr[0] for name in JOINTS]
        site = model.site("tcp")
        self.tcp = site.id
        self.tool = np.eye(4)
        self.tool[:3, 3] = site.pos
        self.tool[:3, :3] = Rotation.from_quat(site.quat[[1, 2, 3, 0]]).as_matrix()

    @classmethod
    def station(cls) -> "Chain":
        """Return a chain calibrated for the station's raw encoder angles."""
        return cls(_kinematic_model())

    def fk(self, joints_rad: np.ndarray) -> np.ndarray:
        """Return the base_link-to-TCP transform in metres."""
        data = self.workspace.data
        data.qpos[self.joints] = joints_rad + self.offsets_rad
        mujoco.mj_kinematics(self.model, data)
        pose = np.eye(4)
        pose[:3, :3] = data.site_xmat[self.tcp].reshape(3, 3)
        pose[:3, 3] = data.site_xpos[self.tcp]
        return pose

    def fk_jacobian(self, joints_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the TCP transform and the six arm columns of its geometric Jacobian in the base frame."""
        pose = self.fk(joints_rad)
        mujoco.mj_comPos(self.model, self.workspace.data)
        jacobian = np.empty((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.workspace.data, jacobian[:3], jacobian[3:], self.tcp)
        return pose, jacobian[:, self.dofs]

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
