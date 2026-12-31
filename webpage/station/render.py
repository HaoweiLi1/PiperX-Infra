"""Render the station at one measured or recorded pose with an optional sent-pose overlay.

Input poses contain six raw encoder angles (rad) and total jaw opening (m). The camera orbits the
workspace in degrees at a distance in metres. Output is a BGR preview with TCP positions in base metres.
"""

from concurrent.futures import ThreadPoolExecutor
import threading
import xml.etree.ElementTree as ET

import numpy as np
from flask import jsonify, request

from src.robot.model import StationModel, arm_xml, load_calibration
from src.utils.config import load


def scene_xml():
    """Light the URDF meshes and surveyed tabletop without changing the control or policy scenes."""
    scene = ET.fromstring(arm_xml(table=True, calibrated=False))
    scene.append(ET.fromstring("""<visual>
        <global offwidth="960" offheight="480" fovy="37"/>
        <map fogstart="1.2" fogend="4"/>
        <rgba fog=".76 .8 .82 1"/>
        <headlight ambient=".38 .39 .4" diffuse=".28 .28 .28" specular=".12 .12 .12"/>
    </visual>"""))
    scene.find("asset").extend(ET.fromstring("""<assets>
        <texture type="skybox" builtin="gradient" rgb1=".66 .73 .81" rgb2=".87 .89 .9" width="128" height="128"/>
        <texture name="floor" type="2d" builtin="checker" rgb1=".5 .53 .54" rgb2=".48 .51 .52"
                 width="128" height="128"/>
        <material name="floor" texture="floor" texuniform="true" specular="0"/>
        <texture name="grid" type="2d" builtin="flat" mark="edge" rgb1=".68 .61 .52" markrgb=".645 .58 .495"
                 width="200" height="200"/>
        <material name="worktop" texture="grid" texuniform="true" texrepeat="5 5" specular=".05"/>
    </assets>"""))
    world = scene.find("worldbody")
    world.extend(ET.fromstring("""<lights>
        <light directional="true" pos=".25 -.6 2" dir=".1 .4 -1" diffuse=".58 .56 .53"
               specular=".35 .35 .35" castshadow="true"/>
        <light directional="true" pos="-.5 .6 2" dir=".45 -.45 -1" diffuse=".26 .3 .33"
               specular=".2 .2 .2" castshadow="false"/>
    </lights>"""))
    survey = load("tabletop")
    floor_z = -survey["height_m"] - survey["spacer_m"]
    ET.SubElement(world, "geom", type="plane", pos=f"0 0 {floor_z}", size="0 0 .1", material="floor")
    world.find("geom[@name='table']").set("material", "worktop")
    for mesh in world.iterfind(".//geom[@type='mesh']"):
        light = mesh.get("name") in ("link2", "link3", "link5")
        mesh.set("rgba", ".32 .37 .4 1" if light else ".18 .21 .23 1")
    world.find(".//site[@name='tcp']").attrib.update(size=".007", rgba=".07 .95 .64 1")
    return ET.tostring(scene, encoding="unicode")


class StationView:
    """One offscreen renderer, camera and model on the same EGL thread."""

    def __init__(self):
        import mujoco

        self.station = StationModel(xml=scene_xml())
        model = self.station.model
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0.175, -0.02, 0.255)
        self.renderer = mujoco.Renderer(model, model.vis.global_.offheight, model.vis.global_.offwidth,
                                       max_geom=2 * (model.ngeom + model.nsite))
        self.options = mujoco.MjvOption()
        self.perturb = mujoco.MjvPerturb()

    def draw(self, pose, sent, offsets, azimuth, elevation, distance):
        """Place raw joints with the selected encoder calibration. No simulation steps or control calls."""
        import mujoco

        station, renderer = self.station, self.renderer
        self.camera.azimuth, self.camera.elevation, self.camera.distance = azimuth, elevation, distance

        def place(values):
            station.place(values[:6] + offsets, values[6])
            return dict(tcp=station.data.site("tcp").xpos.tolist())

        metadata = dict(measured=place(pose), camera=dict(azimuth=azimuth, elevation=elevation, distance=distance))
        mujoco.mj_camlight(station.model, station.data)
        renderer.update_scene(station.data, camera=self.camera)
        if sent is not None:
            metadata["commanded"] = place(sent)
            scene = renderer.scene
            first = scene.ngeom
            mujoco.mjv_addGeoms(station.model, station.data, self.options, self.perturb,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for geom in scene.geoms[first:scene.ngeom]:
                geom.rgba[:] = (1, 0.56, 0.17, 0.21)
        return renderer.render()[..., ::-1], metadata


def install_render_route(app, picture):
    """Flask request threads share one worker. It starts on the first frame and owns the GL context."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="station-render")
    worker = threading.local()

    def render(*args):
        if not hasattr(worker, "view"):
            worker.view = StationView()
        return worker.view.draw(*args)

    @app.get("/render")
    def render_pose():
        args = request.args

        def vector(name, size):
            values = np.asarray(args[name].split(","), dtype=float)
            if len(values) != size or not np.isfinite(values).all():
                raise ValueError(f"Expected {size} values for {name}")
            return values

        try:
            pose = vector("pose", 7)
            sent = vector("sent", 7) if "sent" in args else None
            offsets = vector("offsets", 6) if "offsets" in args else load_calibration()["applied_offsets_rad"]
            camera = (float(args.get("azimuth", 113)), float(args.get("elevation", -23)),
                      float(args.get("distance", 1.12)))
        except ValueError as exc:
            return jsonify(ok=False, error=str(exc)), 400
        image, metadata = pool.submit(render, pose, sent, offsets, *camera).result()
        return picture(image, **metadata)
