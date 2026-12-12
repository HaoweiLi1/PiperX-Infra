"""Camera pictures for the station page, read from the shared caches of the camera workers.

Input: the frame caches of the station camera units (scripts/station.sh start cameras); a camera is named by its
key in config/camera.yaml. Output: the camera's latest RGB picture as a JPEG data URL with its age in seconds
over GET /camera/<camera>/frame. Nothing here opens a device.
"""

import base64
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
from flask import jsonify

from src.camera.camera import read_shared
from src.utils.config import load

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

MAX_FRAME_AGE_S = load("camera")["capture"]["max_frame_age_s"]
CAMERAS = load("camera")["cameras"]


def json_value(value) -> Any:
    """Return image and calibration values converted into JSON-compatible Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def image_packet(image, **metadata) -> dict:
    """Return a BGR image as a JPEG data URL with its size and the given metadata."""
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("Could not encode the camera image")
    image_url = "data:image/jpeg;base64," + base64.b64encode(cast("ReadableBuffer", encoded)).decode("ascii")
    return dict(image=image_url, width=image.shape[1], height=image.shape[0], **json_value(metadata))


def camera_picture(camera: str) -> dict:
    """Return the fresh RGB picture of one camera.

    A missing, stopped or expired picture raises ValueError; an old picture is never served in its place.
    """
    rgb, meta = read_shared(Path(CAMERAS[camera]["cache"]))
    if not meta.get("ok", True):
        raise ValueError(meta["error"])
    age_s = time.monotonic() - meta["received_monotonic_s"]
    if not 0 <= age_s <= MAX_FRAME_AGE_S:
        raise ValueError("Waiting for a fresh picture")
    return dict(image_packet(rgb), age_s=age_s)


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
