"""The layout recorded datasets, training sets and policy observations share: the views, the state and the action.

A dataset is a LeRobot dataset (format v3.0). One frame holds `observation.images.<view>` for every view of
config/recording.yaml, `observation.state` and `action`: six joint angles in radians followed by the jaw
opening in metres, measured for the state and commanded for the action (`absolute_joint_jaw_m`).
"""

import json
from pathlib import Path

import numpy as np

from src.robot.arm import JOINTS
from src.utils.config import load

ROBOT_TYPES = {False: "piper_x", True: "piper_x_simulated"}  # Simulated arm -> the dataset's robot type.
ACTION_CONTRACT = "absolute_joint_jaw_m"
ACTION_SOURCES = ("servo_command", "policy_target")
DEPTH_LAYOUT = "uint16, horizontal delta + 128, low then high byte planes"
TRAINING_SCHEMA = "piperx-infra-training-set"
VALUE_NAMES = [*JOINTS, "gripper"]  # Names of the seven values of `observation.state` and `action`.


def view_shapes(settings: dict | None = None) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    """Return each view's camera (height, width) and recorded (height, width), pixels.

    A camera picture wider than `width_px` of the recording settings is recorded scaled down to that width.
    """
    settings = settings or load("recording")
    cameras, width = load("camera")["cameras"], settings["width_px"]
    shapes = {}
    for view, camera in settings["images"].items():
        h, w = cameras[camera]["height"], cameras[camera]["width"]
        shapes[view] = ((h, w), (round(h * width / w), width) if w > width else (h, w))
    return shapes


def features(shapes: dict[str, tuple[int, int]]) -> dict:
    """Return the LeRobot features of a dataset whose views have these (height, width) in pixels."""
    values = {"dtype": "float32", "shape": (len(VALUE_NAMES),), "names": VALUE_NAMES}
    return {
        **{f"observation.images.{view}": {"dtype": "video", "shape": (*shape, 3),
                                         "names": ["height", "width", "channels"]}
           for view, shape in shapes.items()},
        "observation.state": values,
        "action": values,
    }


def validate_layout(info: dict, views: list[str], *, fps: int | None = None) -> None:
    """ValueError unless a dataset's metadata has this rate, these views and the seven value names in order."""
    if fps is not None and info["fps"] != fps:
        raise ValueError(f"The dataset is {info['fps']} Hz; expected {fps} Hz")
    layout = info["features"]
    images = sorted(key for key in layout if key.startswith("observation.images."))
    if images != sorted(views):
        raise ValueError(f"The dataset has {images}; this layout expects {views}")
    for key in views:
        spec = layout[key]
        if spec["dtype"] != "video" or len(spec["shape"]) != 3 or spec["shape"][-1] != 3:
            raise ValueError(f"{key} must be an RGB video")
    for key in ("observation.state", "action"):
        if layout[key]["dtype"] != "float32" or tuple(layout[key]["shape"]) != (len(VALUE_NAMES),):
            raise ValueError(f"{key} must be a float32 vector of length {len(VALUE_NAMES)}")
        if layout[key]["names"] != VALUE_NAMES:
            raise ValueError(f"{key} must be {VALUE_NAMES} in this order")


def observation(images: dict, joints_rad, opening_m: float) -> dict:
    """Pack RGB views by short name and the measured encoder angles and total jaw opening."""
    return {**{f"observation.images.{view}": image for view, image in images.items()},
            "observation.state": np.array([*joints_rad, opening_m], np.float32)}


def mock_observation(row: dict) -> dict:
    """Return black views of the recorded sizes and the measured state, for a run without cameras."""
    images = {view: np.zeros((*size, 3), np.uint8) for view, (_, size) in view_shapes().items()}
    return observation(images, row["measured_rad"], row["measured_gripper_m"])


def depth_path(root: Path, episode: int) -> Path:
    """Path of optional registered depth in an original LeRobot recording."""
    return root / "depth" / f"episode-{episode:06d}.arrow"


def depth_views(root: Path, episode: int) -> list[str]:
    """Read the available depth columns without decoding any images."""
    path = depth_path(root, episode)
    if not path.is_file():
        return []
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as source:
        return pa.ipc.open_file(source).schema.names[1:]


def read_depth(root: Path, episode: int, frame: int, *, view: str | None = None) -> dict[str, tuple[np.ndarray, dict]]:
    """Read one episode-local frame by index. Each view holds uint16 codes and metadata including scale_mm."""
    return next(depth_frames(root, episode, start=frame, view=view))


def depth_frames(root: Path, episode: int, *, start=0, view=None):
    """Decode native depth in frame order without reopening the file between frames."""
    import pyarrow as pa

    with pa.memory_map(str(depth_path(root, episode)), "r") as source:
        reader = pa.ipc.open_file(source)
        if view is not None:
            fields = [0, reader.schema.names.index(view)]
            reader = pa.ipc.open_file(source, options=pa.ipc.IpcReadOptions(included_fields=fields))
        for index in range(start, reader.num_record_batches):
            batch = reader.get_batch(index)
            metadata = json.loads(batch.column("metadata")[0].as_py())
            samples = {}
            for view in batch.schema.names[1:]:
                info = metadata[view]
                intrinsic = info["intrinsics"]
                planes = np.frombuffer(batch.column(view)[0].as_buffer(), dtype=np.uint8)
                shape = intrinsic["height"], intrinsic["width"]
                raw = planes.reshape(2, -1).T.copy().view("<u2").reshape(shape)
                if reader.schema.metadata[b"layout"] == DEPTH_LAYOUT.encode():
                    raw -= 128
                    np.cumsum(raw, axis=1, dtype=np.uint16, out=raw)
                samples[view] = raw, info
            yield samples


def sensor_path(root: Path, episode: int) -> Path:
    """Indexed telemetry and camera provenance of a station recording, independent of depth."""
    return root / "sensors" / f"episode-{episode:06d}.arrow"


def servo_origin(root: Path, episode: int) -> float | None:
    """Monotonic time of the first command, absent on older recordings with only image-rate feedback."""
    import pyarrow as pa

    with pa.memory_map(str(sensor_path(root, episode)), "r") as source:
        reader = pa.ipc.open_file(source)
        if "intervening" in reader.schema.names:
            return json.loads(reader.get_batch(0).column("sample")[0].as_py())["arm"]["command"]["monotonic_s"]


def sensor_intervals(root: Path, episode: int, start=0, stop=None):
    """Read [start, stop) by image index. Each image owns its anchor and the ticks before the next anchor."""
    import pyarrow as pa

    with pa.memory_map(str(sensor_path(root, episode)), "r") as source:
        reader = pa.ipc.open_file(source)
        if "intervening" not in reader.schema.names:
            raise ValueError(f"episode {episode}: no intervening servo ticks in sensor schema")
        for index in range(start, reader.num_record_batches if stop is None else stop):
            batch = reader.get_batch(index)
            yield json.loads(batch.column("sample")[0].as_py()), json.loads(batch.column("intervening")[0].as_py())


def iter_servo(root: Path, episode: int):
    """Yield every recorded servo tick once, from the first sampled state through the stop request."""
    last = None
    for sample, between in sensor_intervals(root, episode):
        arm = sample["arm"]
        if arm["sequence"] != last:
            yield arm
        yield from between
        last = arm["sequence"]


def read_sensors(root: Path, episode: int, frame: int) -> dict:
    """Read one recording tick and its original calibration without loading RGB or depth pixels."""
    import pyarrow as pa

    with pa.memory_map(str(sensor_path(root, episode)), "r") as source:
        reader = pa.ipc.open_file(source)
        station = json.loads(reader.schema.metadata[b"station"])
        sample = json.loads(reader.get_batch(frame).column("sample")[0].as_py())
    for view, camera in sample["cameras"].items():
        camera.update(station["cameras"][view])
        optics = camera["intrinsics"]
        camera["recorded_intrinsics"] = None
        if optics:
            height, width = camera["recorded_shape"]
            x, y = width / optics["width"], height / optics["height"]
            # OpenCV resize maps pixel centres, including the half-pixel shift of the principal point.
            camera["recorded_intrinsics"] = dict(width=width, height=height, fx=x * optics["fx"], fy=y * optics["fy"],
                                                 cx=x * (optics["cx"] + 0.5) - 0.5, cy=y * (optics["cy"] + 0.5) - 0.5)
        calibration = camera["calibration"]
        camera["T_reference_upright"] = None
        if calibration and camera["rotation_deg"] is not None:
            transform = np.asarray(calibration["extrinsics"]["T_reference_camera"])
            if camera["rotation_deg"] == 180:
                transform = transform @ np.diag([-1, -1, 1, 1])
            camera["T_reference_upright"] = transform.tolist()
    return dict(station, **sample, frame_index=frame)
