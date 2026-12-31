"""Station observations for recording and inference, from camera caches or the simulated arm.

Inputs are measured encoder radians, jaw opening in metres and camera RGB with host monotonic timestamps.
Outputs use the dataset's view names, uint8 RGB sizes and float32 state. No device is opened here.
"""

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from functools import partial
import time

import cv2
import numpy as np

from src.camera.camera import cache_dir, read_shared
from src.utils.config import load
from src.utils.dataset import observation, view_shapes

Reader = Callable[..., tuple[np.ndarray, float] | tuple[np.ndarray, float, dict]]


class StaleObservation(ValueError):
    """The current sensor stream cannot supply a complete observation."""


def cache_readers() -> dict[str, Reader]:
    """Read the configured workers' BGR caches as RGB, retaining the time the frame was received."""
    def read(path, *, depth=False):
        bgr, meta = read_shared(path, depth=depth)
        if not meta.get("ok", True):
            raise StaleObservation(meta["error"])
        if depth and "depth" not in meta:
            raise StaleObservation(f"No registered depth in {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), meta["received_monotonic_s"], meta

    return {view: partial(read, cache_dir(camera)) for view, camera in load("recording")["images"].items()}


class CameraViews:
    """Build an observation from one arm sample and the most recent frame of each camera."""

    def __init__(self, readers: dict[str, Reader], settings: dict):
        if set(readers) != set(settings["images"]):
            raise ValueError("The readers must be the views of recording.images")
        self.readers = readers
        self.sizes = view_shapes(settings)
        self.max_age_s = settings["max_age_s"]

    def from_servo(self, row: dict) -> dict:
        """Read the same observation for a policy receiving a local servo row."""
        return self(row["measured_rad"], row["measured_gripper_m"], row["feedback_stamp_s"])

    def __call__(self, joints_rad, opening_m: float, stamp_s: float, *, depth_views=(), cameras=None) -> dict:
        now = time.monotonic()
        if now - stamp_s > self.max_age_s["arm"]:
            raise StaleObservation("The arm's feedback is stale")
        depth = dict.fromkeys(depth_views) if depth_views else None
        frame = observation(self.read_images(depth, cameras), joints_rad, opening_m)
        if depth:
            frame["depth"] = depth
        return frame

    def read_images(self, depth: dict | None = None, cameras: dict | None = None) -> dict[str, np.ndarray]:
        """Read fresh RGB at recording size, filling requested depth views at full sensor resolution."""
        images = {}
        for view, read in self.readers.items():
            paired = depth is not None and view in depth
            picture, received_s, *details = read(depth=True) if paired else read()
            if paired or cameras is not None:
                meta = details[0] if details else {}
                optics = meta.get("calibration", {})
                info = dict(
                    camera_id=meta.get("camera_id"), stream_id=meta.get("stream_id"), sequence=meta.get("sequence"),
                    color_stamp_us=meta.get("sdk_timestamp_us"), color_device_stamp_us=meta.get("device_timestamp_us"),
                    color_monotonic_s=received_s, rotation_deg=meta.get("rotation_deg"),
                    intrinsics=optics.get("rgb"), distortion=optics.get("rgb_distortion"),
                )
                if paired:
                    info.update(meta["depth"])
                    received_s = min(received_s, info["depth_monotonic_s"])
                    depth[view] = (meta["depth_raw"], info)
                if cameras is not None:
                    cameras[view] = dict(
                        info, frame_id=meta.get("frame_id"), device_info=meta.get("device_info"),
                        configured_serial=meta.get("configured_serial"), transport=meta.get("transport"),
                        color_controls=meta.get("color_controls"), fps=meta.get("fps"),
                        native_intrinsics=optics.get("native_rgb"), native_distortion=optics.get("native_distortion"),
                        registered_depth=optics.get("registered_depth"),
                    )
            if time.monotonic() - received_s > self.max_age_s["picture"]:
                raise StaleObservation(f"The {view} view is stale")
            source, size = self.sizes[view]
            if picture.shape != (*source, 3) or picture.dtype != np.uint8:
                raise ValueError(f"The {view} view is not {source} RGB")
            if source != size:
                picture = cv2.resize(picture, size[::-1], interpolation=cv2.INTER_AREA)
            images[view] = np.ascontiguousarray(picture)
        return images


@contextmanager
def rendered_views():
    """Render three views at one measured pose. The virtual mounts are illustrative, in local body frames."""
    import mujoco

    from src.robot.model import StationModel

    sizes = {view: size for view, (_, size) in view_shapes().items()}
    station = StationModel(load("camera")["simulated_views"])
    model, data = station.model, station.data
    with ExitStack() as stack:
        renderers = {size: stack.enter_context(mujoco.Renderer(model, *size)) for size in set(sizes.values())}

        def observe(row: dict) -> dict:
            joints, opening = row["measured_rad"], row["measured_gripper_m"]
            station.place(joints, opening)
            mujoco.mj_camlight(model, data)
            images = {}
            for view, size in sizes.items():
                renderer = renderers[size]
                renderer.update_scene(data, camera=view)
                images[view] = renderer.render()
            return observation(images, joints, opening)

        yield observe
