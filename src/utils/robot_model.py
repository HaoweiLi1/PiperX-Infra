"""PiPER-X model facts: joint names, limits from the vendor URDF, simulation origin correction.

The vendor URDF is immutable. The origin correction is q_model_effective = q_encoder + offset,
applied in the parent transform of a joint when a MuJoCo model is built, never to transmitted
targets. Joint values are radians and positions metres.
"""

import xml.etree.ElementTree as ET
from functools import cache
from typing import cast

import numpy as np

from src.utils.config import load
from src.utils.paths import EXTERNAL_DIR

JOINTS = [f"joint{i}" for i in range(1, 7)]
URDF_PACKAGE_DIR = EXTERNAL_DIR / "agx_arm_urdf/piper_x"
URDF_PATH = URDF_PACKAGE_DIR / "urdf/piper_x_description.urdf"
# Joint origin offsets beyond this are a configuration mistake, not a calibration.
MAX_ORIGIN_OFFSET_DEG = 30.0


@cache
def joint_position_limits() -> list[tuple[float, float]]:
    """Return the (lower, upper) position limit of joint1..joint6 from the vendor URDF."""
    root = ET.parse(URDF_PATH).getroot()
    limits = []
    for name in JOINTS:
        limit = cast(ET.Element, root.find(f"joint[@name='{name}']/limit"))
        limits.append((float(limit.attrib["lower"]), float(limit.attrib["upper"])))
    return limits


def load_calibration() -> dict:
    """Return the joint-origin calibration (pose_calibration of config/robot.yaml) with applied_offsets_rad added."""
    config = dict(load("robot")["pose_calibration"])
    offsets = np.asarray(config["joint_origin_offsets_deg"], dtype=float)
    if (
        offsets.shape != (6,)
        or not np.isfinite(offsets).all()
        or np.max(np.abs(offsets)) > MAX_ORIGIN_OFFSET_DEG
    ):
        raise ValueError("Invalid simulation joint-origin calibration")
    if type(config["enabled"]) is not bool:
        raise ValueError("Calibration enabled must be boolean")
    config["applied_offsets_rad"] = np.radians(offsets if config["enabled"] else np.zeros(6)).tolist()
    return config


def corrected_origin_quat(rpy, axis, offset):
    """MuJoCo wxyz quaternion for origin * rotation(joint axis, offset)."""
    # SciPy is imported here because only the Python 3.11 side builds corrected models.
    from scipy.spatial.transform import Rotation

    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    rotation = Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(axis * offset)
    return rotation.as_quat()[[3, 0, 1, 2]]


@cache
def urdf_chain():
    """Read the six joint origins and axes from the unchanged vendor URDF."""
    from scipy.spatial.transform import Rotation

    root = ET.parse(URDF_PATH).getroot()
    chain = []
    for name in JOINTS:
        joint = cast(ET.Element, root.find(f"joint[@name='{name}']"))
        origin = cast(ET.Element, joint.find("origin"))
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        axis = np.fromstring(cast(str, cast(ET.Element, joint.find("axis")).get("xyz")), sep=" ")
        chain.append((transform, axis / np.linalg.norm(axis)))
    return chain


def tcp_kinematics(joint_positions_rad) -> tuple[np.ndarray, np.ndarray]:
    """Return TCP transform and linear Jacobian (3x6, metres/radian) from raw encoder radians.

    URDF joint origins and the configured origin offsets define the same chain as src.robot.ik. This
    computation needs no simulator; offsets change the model, never the encoder record.
    """
    from scipy.spatial.transform import Rotation

    joints = np.asarray(joint_positions_rad, dtype=float)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("A taught pose needs six finite raw joint angles in radians")
    transform = np.eye(4)
    axes, origins = [], []
    offsets = load_calibration()["applied_offsets_rad"]
    for (origin, axis), angle, offset in zip(urdf_chain(), joints, offsets):
        transform = transform @ origin
        axes.append(transform[:3, :3] @ axis)
        origins.append(transform[:3, 3].copy())
        rotation = np.eye(4)
        rotation[:3, :3] = Rotation.from_rotvec(axis * (angle + offset)).as_matrix()
        transform = transform @ rotation
    tcp = load("robot")["tcp_offset"]
    tool = np.eye(4)
    tool[:3, 3] = tcp[:3]
    tool[:3, :3] = Rotation.from_euler("xyz", tcp[3:6]).as_matrix()
    transform = transform @ tool
    jacobian = np.cross(axes, transform[:3, 3] - np.asarray(origins)).T
    return transform, jacobian
