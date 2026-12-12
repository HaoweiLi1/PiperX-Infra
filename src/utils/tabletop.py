"""Surveyed station tabletop (config/tabletop.yaml) as a box in robot-base metres.

Input: the survey mapping of config/tabletop.yaml. Output: the slab's minimum and maximum corners in
base_link metres (+X toward the person, +Y toward photo-right, +Z up). The collision model reads it.
"""

import numpy as np


def bounds(survey: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return measured tabletop minimum and maximum XYZ coordinates in robot-base metres."""
    values = np.array([survey[k] for k in ("width_m", "depth_m", "height_m", "thickness_m",
                                          "axis_to_right_m", "axis_to_rear_m", "spacer_m")], float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Desk measurements must be finite positive metres")
    width, depth, height, thickness, right, rear, spacer = values
    if right >= width or rear >= depth or thickness >= height:
        raise ValueError("Desk measurements put the robot axis outside the tabletop")
    return np.array([-rear, right - width, -spacer - thickness]), np.array([depth - rear, right, -spacer])
