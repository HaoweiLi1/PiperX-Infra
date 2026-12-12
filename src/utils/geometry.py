"""Checked number lists, rigid-body transforms and the radial tool attitude.

Transforms are 4x4 NumPy matrices with translation in metres; attitudes are 3x3 rotation matrices
in base_link.
"""

import math

import numpy as np
from numpy.typing import NDArray


def numbers(values, count, name="Trajectory values"):
    """Return count finite floats from a list, or reject the named boundary input."""
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)
    ):
        raise ValueError(f"{name} must be a list of {count} finite numbers")
    return list(map(float, values))


def rigid_transform(value) -> NDArray[np.float64]:
    """Return value as a float 4x4 matrix after checking that it is a finite rigid transform."""
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5)
    ):
        raise ValueError("Expected a finite rigid 4x4 transform in metres")
    return matrix


def homogeneous(rotation, translation) -> NDArray[np.float64]:
    """Return the rigid 4x4 transform of a 3x3 rotation and a translation vector."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation).reshape(3)
    return rigid_transform(matrix)


def tool_rotation(point, pitch=np.pi / 2) -> np.ndarray:
    """Return 3x3 orientation matrix for radial approach with jaw closing tangent to base."""
    from scipy.spatial.transform import Rotation

    yaw = np.arctan2(point[1], point[0])
    return (Rotation.from_euler("z", yaw) * Rotation.from_euler("y", pitch)).as_matrix()
