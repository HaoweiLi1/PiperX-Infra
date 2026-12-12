"""Collision check of streamed commands: the calibrated arm and gripper against the table and themselves.

Input: joint radians and the gripper opening in metres. Output: how far, in metres, the deepest unintended
contact penetrates beyond the tolerance, and which two parts touch. The model is the station's calibrated
MuJoCo arm and gripper (`src.robot.model.arm_xml`) with the surveyed tabletop of `config/tabletop.yaml`.
"""

import functools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from src.robot.model import arm_xml
from src.utils.config import load
from src.utils.tabletop import bounds

# The two jaws.
FINGERS = ("gripper_link1", "gripper_link2")


class CollisionModel:
    """Report the deepest contact of one arm pose."""

    def __init__(self):
        self.tolerance_m = load("robot")["protection"]["collision_tolerance_m"]  # Metres, of `self` and `table` contacts.
        root = ET.fromstring(arm_xml())
        world = root.find("worldbody")
        assert world is not None
        # Closed jaws rest against each other by design; their coplanar faces give a contact depth that
        # varies with the arm pose, so the pair is no collision.
        ET.SubElement(ET.SubElement(root, "contact"), "exclude", body1=FINGERS[0], body2=FINGERS[1])
        lower, upper = bounds(load("tabletop"))
        ET.SubElement(world, "geom", name="table", type="box", pos=" ".join(map(str, (lower + upper) / 2)),
                      size=" ".join(map(str, (upper - lower) / 2)))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.arm = [self.model.joint(f"joint{index}").qposadr[0] for index in range(1, 7)]
        self.fingers = [self.model.joint(name).qposadr[0] for name in ("gripper_joint1", "gripper_joint2")]
        self.parts = [
            self.model.geom(index).name or self.model.body(self.model.geom_bodyid[index]).name
            for index in range(self.model.ngeom)
        ]

    def penetration(self, joints_rad: np.ndarray, gripper_m: float) -> tuple[float, str | None]:
        """Return the deepest unintended penetration beyond the tolerance (m) and the touching parts."""
        self.data.qpos[self.arm] = joints_rad
        self.data.qpos[self.fingers] = gripper_m / 2, -gripper_m / 2
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        deepest, pair = 0.0, None
        for contact in self.data.contact[: self.data.ncon]:
            first, second = self.parts[contact.geom1], self.parts[contact.geom2]
            depth = -contact.dist - self.tolerance_m["table" if "table" in (first, second) else "self"]
            if depth > deepest:
                deepest, pair = depth, f"{first} and {second}"
        return deepest, pair


@functools.cache
def station_model() -> CollisionModel:
    """Return this process's collision model of the station, built once."""
    return CollisionModel()
