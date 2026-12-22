"""The station's PiPER-X arm and gripper as MuJoCo XML, built from the vendor URDF.

Input: the vendor URDF and collision meshes (external/agx_arm_urdf), the live joint-origin calibration and the
TCP offset of config/robot.yaml. Output: MJCF in base-frame metres and radians with six rotary joints, two
sliding fingers, the collision mesh of every link and the `tcp` site. With `calibrated` the joint values are
the station's encoder values. The collision model adds the surveyed tabletop and reports penetration in metres.
"""

import xml.etree.ElementTree as ET
from functools import cache
from typing import cast

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from src.robot.arm import JOINTS
from src.utils.config import load
from src.utils.paths import URDF_PACKAGE_DIR, URDF_PATH

FINGERS = ("gripper_link1", "gripper_link2")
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
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    rotation = Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(axis * offset)
    return rotation.as_quat()[[3, 0, 1, 2]]


def _numbers(values):
    """Format values as a space-separated MJCF attribute."""
    return " ".join(str(float(value)) for value in values)


def _tag(parent, element, **attributes):
    """Add a child element whose attributes are the keyword arguments as strings."""
    return ET.SubElement(parent, element, {key: str(value) for key, value in attributes.items()})


def arm_xml(*, calibrated: bool = True, table: bool = False, cameras: dict | None = None) -> str:
    """Return the arm and gripper as MJCF; `calibrated` applies the live joint-origin calibration."""
    root = ET.Element("mujoco", model="PiPER-X")
    _tag(root, "compiler", angle="radian", autolimits="true", balanceinertia="true")
    assets = _tag(root, "asset")
    world = _tag(root, "worldbody")
    arm = ET.parse(URDF_PATH).getroot()
    grip = ET.parse(URDF_PACKAGE_DIR / "urdf/piper_x_with_gripper_description.xacro").getroot()
    links = {element.attrib["name"]: element for element in [*arm.findall("link"), *grip.findall("link")]}
    joints = [*arm.findall("joint"), *grip.findall("joint")]
    offsets = dict(zip(JOINTS, load_calibration()["applied_offsets_rad"])) if calibrated else {}

    def add_link(parent, name, joint=None):
        """Add a URDF link and, recursively, its children as MJCF bodies with joints and collision meshes."""
        if name == "gripper_link":
            return
        attributes = {"name": name}
        if joint is not None:
            origin = joint.find("origin")
            assert origin is not None
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            offset = offsets.get(joint.attrib["name"], 0.0)
            quat = Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]
            if offset:
                axis = joint.find("axis")
                assert axis is not None
                quat = corrected_origin_quat(rpy, np.fromstring(axis.attrib["xyz"], sep=" "), offset)
            attributes.update(pos=origin.get("xyz", "0 0 0"), quat=_numbers(quat))
        body = _tag(parent, "body", **attributes)
        link = links[name]
        inertial = link.find("inertial")
        if inertial is not None and name != "base_link":
            origin = inertial.find("origin")
            mass = inertial.find("mass")
            inertia = inertial.find("inertia")
            assert origin is not None and mass is not None and inertia is not None
            _tag(body, "inertial", pos=origin.get("xyz", "0 0 0"), mass=mass.attrib["value"],
                 fullinertia=" ".join(inertia.get(key, "0") for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        if joint is not None and joint.attrib["type"] != "fixed":
            limit = joint.find("limit")
            axis = joint.find("axis")
            assert limit is not None and axis is not None
            _tag(body, "joint", name=joint.attrib["name"],
                 type="hinge" if joint.attrib["name"] in JOINTS else "slide", axis=axis.attrib["xyz"],
                 range=f"{limit.attrib['lower']} {limit.attrib['upper']}")
        mesh = link.find("collision/geometry/mesh")
        if mesh is not None:
            filename = mesh.attrib["filename"].rsplit("/", 1)[1]
            _tag(assets, "mesh", name=name, file=URDF_PACKAGE_DIR / "meshes" / filename)
            _tag(body, "geom", name=name, type="mesh", mesh=name)
        if name == "link6":
            tcp = load("robot")["tcp_offset"]
            quat = Rotation.from_euler("xyz", tcp[3:]).as_quat()[[3, 0, 1, 2]]
            _tag(body, "site", name="tcp", pos=_numbers(tcp[:3]), quat=_numbers(quat), size=".003")
        for child_joint in joints:
            parent_link = child_joint.find("parent")
            child_link = child_joint.find("child")
            assert parent_link is not None and child_link is not None
            if parent_link.attrib["link"] == name:
                add_link(body, child_link.attrib["link"], child_joint)

    add_link(world, "base_link")
    if table:
        # The two closed jaws touch by design, and so does link1 on the base it turns on: MuJoCo leaves out a link and
        # its parent by itself, except when the parent is fixed to the world.
        contact = _tag(root, "contact")
        _tag(contact, "exclude", body1=FINGERS[0], body2=FINGERS[1])
        _tag(contact, "exclude", body1="base_link", body2="link1")
        lower, upper = bounds(load("tabletop"))
        _tag(world, "geom", name="table", type="box", pos=_numbers((lower + upper) / 2),
             size=_numbers((upper - lower) / 2))
    if cameras:
        for name, camera in cameras.items():
            body = camera["parent"]
            parent = world if body == "world" else world.find(f".//body[@name='{body}']")
            _tag(parent, "camera", name=name, pos=_numbers(camera["position_m"]),
                 xyaxes=_numbers(camera["xyaxes"]), fovy=camera["fovy_deg"])
    return ET.tostring(root, encoding="unicode")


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


class StationModel:
    """Calibrated arm and table at an encoder pose for rendering or collision queries."""

    def __init__(self, cameras: dict | None = None):
        self.model = mujoco.MjModel.from_xml_string(arm_xml(table=True, cameras=cameras))
        self.data = mujoco.MjData(self.model)
        self.arm = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.fingers = [self.model.joint(name).qposadr[0] for name in ("gripper_joint1", "gripper_joint2")]

    def place(self, joints_rad, gripper_m: float) -> None:
        """Set the six encoder angles and split the total opening between the two sliding fingers."""
        self.data.qpos[self.arm] = joints_rad
        self.data.qpos[self.fingers] = gripper_m / 2, -gripper_m / 2
        mujoco.mj_kinematics(self.model, self.data)


class CollisionModel(StationModel):
    """Report the deepest contact of one arm pose."""

    def __init__(self):
        super().__init__()
        self.tolerance_m = load("robot")["protection"]["collision_tolerance_m"]
        self.parts = [
            self.model.geom(index).name or self.model.body(self.model.geom_bodyid[index]).name
            for index in range(self.model.ngeom)
        ]

    def penetration(self, joints_rad: np.ndarray, gripper_m: float) -> tuple[float, str | None]:
        """Return the deepest unintended penetration beyond the tolerance (m) and the touching parts."""
        self.place(joints_rad, gripper_m)
        mujoco.mj_collision(self.model, self.data)
        deepest, pair = 0.0, None
        for contact in self.data.contact[: self.data.ncon]:
            first, second = self.parts[contact.geom1], self.parts[contact.geom2]
            depth = -contact.dist - self.tolerance_m["table" if "table" in (first, second) else "self"]
            if depth > deepest:
                deepest, pair = depth, f"{first} and {second}"
        return deepest, pair


@cache
def station_model() -> CollisionModel:
    """Return this process's collision model of the station, built once."""
    return CollisionModel()
