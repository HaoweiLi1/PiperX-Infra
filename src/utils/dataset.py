"""The layout recorded datasets, training sets and policy observations share: the views, the state and the action.

A dataset is a LeRobot dataset (format v3.0). One frame holds `observation.images.<view>` for every view of
config/recording.yaml, `observation.state` and `action`: six joint angles in radians followed by the jaw
opening in metres, measured for the state and commanded for the action (`absolute_joint_jaw_m`).
"""

from src.utils.config import load
from src.utils.robot_model import JOINTS

TRAINING_SCHEMA = "socialarm-training-set"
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


def validate_layout(info: dict, fps: int, views: list[str]) -> None:
    """Check the LeRobot metadata before interpreting any values or assigning field names."""
    if info["fps"] != fps:
        raise ValueError(f"The dataset is {info['fps']} Hz; expected {fps} Hz")
    layout = info["features"]
    images = sorted(key for key in layout if key.startswith("observation.images."))
    if images != sorted(views):
        raise ValueError(f"The dataset has {images}; this layout expects {views}")
    for key in images:
        image = layout[key]
        if image["dtype"] != "video" or len(image["shape"]) != 3 or image["shape"][-1] != 3:
            raise ValueError(f"{key} must be a three-channel video")
    for key in ("observation.state", "action"):
        field = layout[key]
        if field["names"] != VALUE_NAMES:
            raise ValueError(f"{key} must be {VALUE_NAMES} in this order")
        if field["dtype"] != "float32" or tuple(field["shape"]) != (len(VALUE_NAMES),):
            raise ValueError(f"{key} must be a float32 vector of length {len(VALUE_NAMES)}")
