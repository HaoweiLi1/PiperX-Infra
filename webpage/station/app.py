"""Station monitor for shared RGB-D frames, robot telemetry, calibration and local episodes.

Only the recording service and calibration session accept commands. All arm data is read-only.
"""

import json
import threading
import time
from urllib.parse import urlsplit

import cv2
from flask import Flask, Response, jsonify, render_template, request

from data_collection import client as recording_client
from src.camera.calibration import CalibrationSession, RobotReader
from src.camera.camera import MAX_FRAME_AGE_S, cache_dir, read_shared
from src.robot.can_link import CanLink, arm_connection
from src.robot.model import FINGERS, StationModel, joint_position_limits
from src.robot.telemetry import read_state
from src.utils.config import load
from src.utils.paths import REPO_ROOT
from webpage.station.replay import install_replay_routes

CAMERAS = load("camera")["cameras"]


def picture(bgr, **metadata):
    """Binary preview with geometry and timing in a small header. Calibration keeps its original pixel grid."""
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("Could not encode the camera image")
    return Response(encoded.tobytes(), mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Frame": json.dumps(metadata)})


def depth_preview(raw, metadata):
    """False colour for display only. Keep invalid zeros black and show the metric scale."""
    far = float(raw.max())
    colors = cv2.applyColorMap(cv2.convertScaleAbs(raw, alpha=255 / (far or 1)), cv2.COLORMAP_TURBO)
    colors[raw == 0] = 0
    return picture(colors, far_mm=far * metadata["scale_mm"])


def install_camera_routes(app):
    """Read only the requested stream from its camera worker."""
    @app.get("/camera/<camera>/frame")
    def camera_frame(camera):
        if camera not in CAMERAS:
            return jsonify(ok=False, error="Unknown camera"), 404
        try:
            depth = "depth" in request.args
            bgr, meta = read_shared(cache_dir(camera), depth=depth)
            if not meta.get("ok", True):
                raise ValueError(meta["error"])
            if depth and "depth_raw" not in meta:
                raise ValueError("Depth capture is off")
            stamp = meta["depth"]["depth_monotonic_s"] if depth else meta["received_monotonic_s"]
            age_s = time.monotonic() - stamp
            if not 0 <= age_s <= MAX_FRAME_AGE_S:
                raise ValueError("Waiting for a fresh picture")
            if depth:
                return depth_preview(meta["depth_raw"], meta["depth"])
            height, width = bgr.shape[:2]
            preview = load("recording")["width_px"]
            if width > preview and "full" not in request.args:
                bgr = cv2.resize(bgr, (preview, round(height * preview / width)), interpolation=cv2.INTER_AREA)
            return picture(bgr, width=width, height=height, age_s=age_s, sequence=meta["sequence"])
        except (ValueError, OSError) as exc:
            return jsonify(ok=False, error=str(exc)), 503


def arm_map(station, pose):
    """Joint origins, fingertips and TCP in base-frame metres, from the simulator's encoder mapping."""
    station.place(pose["joint_positions_rad"], pose["gripper_opening_m"])
    data = station.data
    links = ["base_link", *(f"link{i}" for i in range(1, 7))]
    return dict(links=[data.body(name).xpos.tolist() for name in links],
                jaws=[data.body(name).xpos.tolist() for name in FINGERS], tcp=data.site("tcp").xpos.tolist())


def cache_frames(camera):
    """Return the call that reads one camera's shared picture, for the calibration session."""
    return lambda: read_shared(cache_dir(camera))


def create_app():
    """Return the station page app with its camera, calibration, recording and state routes."""
    app = Flask(__name__)
    app.json.sort_keys = False
    install_camera_routes(app)
    install_replay_routes(app, depth_preview)
    station = None
    map_lock = threading.Lock()
    session = CalibrationSession(cache_frames, REPO_ROOT, RobotReader(read_state))
    can_link = CanLink(load("robot")["can"]["arm"])

    @app.before_request
    def same_origin():
        """Refuse a POST from another origin."""
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if ((origin and urlsplit(origin).netloc != request.host)
                    or request.headers.get("Sec-Fetch-Site") == "cross-site"):
                return jsonify(ok=False, error="Only local same-origin requests are allowed"), 403

    @app.get("/")
    def page():
        """Serve the station page."""
        settings = load("recording")
        return render_template("station.html", views=settings["images"], depth=settings["depth_views"],
                               limits=joint_position_limits())

    @app.get("/state")
    def state():
        """Return robot feedback and the arm connection status."""
        nonlocal station
        feedback = read_state()
        if "map" in request.args and feedback["fresh"]:
            with map_lock:
                if station is None:
                    station = StationModel()
                feedback["mapping"] = dict(measured=arm_map(station, feedback),
                                           commanded=arm_map(station, feedback["command"]))
        backend = "sim" if feedback.get("simulation") else "real"
        link = arm_connection(can_link.state(), backend, feedback["fresh"])
        return jsonify(ok=True, robot=feedback, robot_link=link)

    @app.route("/calibration", methods=["GET", "POST"])
    def calibration():
        """Return the calibration state, or apply one calibration command."""
        try:
            if request.method == "POST":
                if not session.lock.acquire(blocking=False):
                    raise ValueError("A calibration operation is still running")
                try:
                    session.command(request.get_json() or {})
                finally:
                    session.lock.release()
            return jsonify(ok=True, calibration=session.state())
        except (ValueError, OSError, TimeoutError) as exc:
            return jsonify(ok=False, error=str(exc)), 400

    @app.get("/calibration/frame")
    def calibration_frame():
        """Return the calibration preview image with the detected board corners."""
        try:
            frame, observation = session.preview()
            return picture(frame["rgb"][..., ::-1], corners=observation["corners"].tolist(),
                           ids=observation["ids"].tolist(), reason=observation["reason"])
        except (ValueError, OSError) as exc:
            return jsonify(ok=False, error=str(exc)), 503

    @app.route("/recording", methods=["GET", "POST"])
    def recording():
        """Forward status, start and stop to the recording service."""
        try:
            if request.method == "GET":
                result = recording_client.status()
            else:
                match request.get_json():
                    case {"action": "start"} as data:
                        result = recording_client.start(data.get("label", ""))
                    case {"action": "stop"}:
                        result = recording_client.stop()
                    case _:
                        return jsonify(ok=False, error="Expected recording action start or stop"), 400
        except OSError:
            error = "The recording service is not running (scripts/station.sh start recorder)"
            return jsonify(ok=False, error=error), 503
        return jsonify(result), 200 if result.get("ok") else 400

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=load("ports")["station_page"], threaded=True, use_reloader=False)
