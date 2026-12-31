"""Flask app of the station page: the recorded camera views, hand-eye calibration, episode recording, arm status.

Input: the shared camera caches, robot feedback and the recording service. Output: one page on its
config/ports.yaml port and five JSON routes: /state, /camera/<camera>/frame, /calibration, /calibration/frame
and /recording. The page opens no camera and sends no robot command; calibration writes the camera's calibration
block of config/camera.yaml when the operator applies it. Run as a station unit (scripts/station.sh start page).
"""

import base64
import time
from urllib.parse import urlsplit

import cv2
from flask import Flask, jsonify, render_template, request

from data_collection import client as recording_client
from src.camera.calibration import CalibrationSession, RobotReader
from src.camera.camera import MAX_FRAME_AGE_S, cache_dir, read_shared
from src.robot.can_link import CanLink, arm_connection
from src.robot.model import joint_position_limits
from src.robot.telemetry import read_state
from src.utils.config import load
from src.utils.paths import REPO_ROOT

CAMERAS = load("camera")["cameras"]


def image_packet(image, **metadata) -> dict:
    """Return a BGR image as a JPEG data URL with its size and the given metadata."""
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("Could not encode the camera image")
    image_url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
    return dict(image=image_url, width=image.shape[1], height=image.shape[0], **metadata)


def camera_picture(camera: str) -> dict:
    """Return the fresh RGB picture of one camera.

    A missing, stopped or expired picture raises ValueError; an old picture is never served in its place.
    """
    bgr, meta = read_shared(cache_dir(camera))
    if not meta.get("ok", True):
        raise ValueError(meta["error"])
    age_s = time.monotonic() - meta["received_monotonic_s"]
    if not 0 <= age_s <= MAX_FRAME_AGE_S:
        raise ValueError("Waiting for a fresh picture")
    return dict(image_packet(bgr), age_s=age_s)


def install_camera_routes(app) -> None:
    """Register GET /camera/<camera>/frame for every camera of config/camera.yaml."""
    @app.get("/camera/<camera>/frame")
    def camera_frame(camera):
        """Return the fresh picture of one camera, or 503 with the reason."""
        headers = {"Cache-Control": "no-store"}
        if camera not in CAMERAS:
            return jsonify(ok=False, error="Unknown camera"), 404, headers
        try:
            return jsonify(ok=True, **camera_picture(camera)), 200, headers
        except (ValueError, OSError) as exc:
            return jsonify(ok=False, error=str(exc)), 503, headers


def cache_frames(camera):
    """Return the call that reads one camera's shared picture, for the calibration session."""
    return lambda: read_shared(cache_dir(camera))


def create_app():
    """Return the station page app with its camera, calibration, recording and state routes."""
    app = Flask(__name__)
    install_camera_routes(app)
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
        return render_template("station.html", views=load("recording")["images"], limits=joint_position_limits())

    @app.get("/state")
    def state():
        """Return robot feedback and the arm connection status."""
        feedback = read_state()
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
            packet = image_packet(frame["rgb"][..., ::-1], corners=observation["corners"].tolist(),
                                  ids=observation["ids"].tolist(), reason=observation["reason"])
            return jsonify(ok=True, **packet), 200, {"Cache-Control": "no-store"}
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
