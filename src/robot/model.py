"""The station's PiPER-X arm and gripper as MuJoCo XML, built from the vendor URDF.

Input: the vendor URDF and collision meshes (external/agx_arm_urdf), the live joint-origin calibration and the
TCP offset of config/robot.yaml. Output: MJCF in base-frame metres and radians with six rotary joints, two
sliding fingers, the collision mesh of every link and the `tcp` site. With `calibrated` the joint values are
the station's encoder values. The collision check (src.robot.collision) adds the tabletop and a held object.
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from src.utils.config import load
from src.utils.robot_model import URDF_PACKAGE_DIR, corrected_origin_quat, load_calibration

JOINT_NAMES = tuple(f"joint{index}" for index in range(1, 7))


def _numbers(values):
    """Format values as a space-separated MJCF attribute."""
    return " ".join(str(float(value)) for value in values)


def _tag(parent, element, **attributes):
    """Add a child element whose attributes are the keyword arguments as strings."""
    return ET.SubElement(parent, element, {key: str(value) for key, value in attributes.items()})


def arm_xml(*, calibrated: bool = True) -> str:
    """Return the arm and gripper as MJCF; `calibrated` applies the live joint-origin calibration."""
    root = ET.Element("mujoco", model="PiPER-X")
    _tag(root, "compiler", angle="radian", autolimits="true", balanceinertia="true")
    assets = _tag(root, "asset")
    world = _tag(root, "worldbody")
    arm = ET.parse(URDF_PACKAGE_DIR / "urdf/piper_x_description.urdf").getroot()
    grip = ET.parse(URDF_PACKAGE_DIR / "urdf/piper_x_with_gripper_description.xacro").getroot()
    links = {element.attrib["name"]: element for element in [*arm.findall("link"), *grip.findall("link")]}
    joints = [*arm.findall("joint"), *grip.findall("joint")]
    offsets = dict(zip(JOINT_NAMES, load_calibration()["applied_offsets_rad"])) if calibrated else {}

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
                 type="hinge" if joint.attrib["name"] in JOINT_NAMES else "slide", axis=axis.attrib["xyz"],
                 range=f"{limit.attrib['lower']} {limit.attrib['upper']}")
        mesh = link.find("collision/geometry/mesh")
        if mesh is not None:
            filename = mesh.attrib["filename"].rsplit("/", 1)[1]
            _tag(assets, "mesh", name=name, file=URDF_PACKAGE_DIR / "meshes" / filename)
            # The base stands on the table by design, so its mesh takes no part in contacts.
            _tag(body, "geom", name=name, type="mesh", mesh=name,
                 contype=0 if name == "base_link" else 1, conaffinity=0 if name == "base_link" else 1)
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
    return ET.tostring(root, encoding="unicode")
