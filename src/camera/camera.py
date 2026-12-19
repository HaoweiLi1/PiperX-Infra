"""Orbbec cameras through SDK v1: the colour stream of one device, and the shared frame cache.

Calls the SDK library through ctypes and opens only the colour stream; depth is not captured. Each frame keeps
its host-clock timestamp. Shared acquisition only; src/camera/calibration.py owns calibration sessions.

The frame cache in this module is the multi-reader store on tmpfs. The camera producer writes one of four slots
and publishes a small JSON index only after the array is complete, so readers never observe a partly written
frame. Station processes read frames only from this cache.
"""

import ctypes as ct
import json
import math
import os
import platform
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from src.utils.config import load
from src.utils.paths import EXTERNAL_DIR, RUNTIME_DIR

SDK = (
    EXTERNAL_DIR
    / "OrbbecSDK/lib"
    / {"x86_64": "x64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    / "libOrbbecSDK.so"
)
P, U, INT, U64 = ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint64
SENSOR_COLOR, FORMAT_RGB = 2, 22
# SDK v1 Property.h IDs. Exposure uses the device's integer control units.
COLOR_AUTO_EXPOSURE, COLOR_AUTO_WHITE_BALANCE = 2000, 2003
COLOR_INT_CONTROLS = {"exposure": 2001, "gain": 2002, "white_balance": 2004, "brightness": 2005}
SLOT_COUNT = 4
# A frame older than this is stale to its producer and to every reader; seconds.
MAX_FRAME_AGE_S = load("camera")["capture"]["max_frame_age_s"]
# A producer without a published frame for this long raises CameraStopped; seconds.
FRAME_TIMEOUT_S = load("camera")["capture"]["frame_timeout_s"]


class _Intrinsic(ct.Structure):
    """SDK OBCameraIntrinsic: focal lengths and principal point in pixels, image size."""
    _pack_ = 1
    _fields_ = [
        ("fx", ct.c_float),
        ("fy", ct.c_float),
        ("cx", ct.c_float),
        ("cy", ct.c_float),
        ("width", ct.c_int16),
        ("height", ct.c_int16),
    ]


class _Distortion(ct.Structure):
    """SDK OBCameraDistortion: radial k1-k6 and tangential p1, p2 coefficients."""
    _pack_ = 1
    _fields_ = [(k, ct.c_float) for k in ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")]


class _CameraParam(ct.Structure):
    """SDK OBCameraParam: depth and colour intrinsics, distortion and the depth-to-colour transform."""
    _pack_ = 1  # SDK ObTypes.h uses #pragma pack(push, 1).
    _fields_ = [
        ("depthIntrinsic", _Intrinsic),
        ("rgbIntrinsic", _Intrinsic),
        ("depthDistortion", _Distortion),
        ("rgbDistortion", _Distortion),
        ("rot", ct.c_float * 9),
        ("trans", ct.c_float * 3),
        ("isMirrored", ct.c_bool),
    ]


_SIGNATURES = {
    "ob_set_logger_to_console": (None, [INT]),
    "ob_set_logger_to_file": (None, [INT, ct.c_char_p]),
    "ob_create_pipeline": (P, []),
    "ob_create_context": (P, []),
    "ob_query_device_list": (P, [P]),
    "ob_device_list_device_count": (U, [P]),
    "ob_device_list_get_device_pid": (INT, [P, U]),
    "ob_device_list_get_device_serial_number": (ct.c_char_p, [P, U]),
    "ob_device_list_get_device": (P, [P, U]),
    "ob_create_pipeline_with_device": (P, [P]),
    "ob_delete_device_list": (None, [P]),
    "ob_delete_context": (None, [P]),
    "ob_pipeline_get_device": (P, [P]),
    "ob_device_set_bool_property": (None, [P, INT, ct.c_bool]),
    "ob_device_get_bool_property": (ct.c_bool, [P, INT]),
    "ob_device_set_int_property": (None, [P, INT, INT]),
    "ob_device_get_int_property": (INT, [P, INT]),
    "ob_device_get_device_info": (P, [P]),
    "ob_device_info_name": (ct.c_char_p, [P]),
    "ob_device_info_serial_number": (ct.c_char_p, [P]),
    "ob_device_info_firmware_version": (ct.c_char_p, [P]),
    "ob_device_info_usb_type": (ct.c_char_p, [P]),
    "ob_delete_device_info": (None, [P]),
    "ob_delete_device": (None, [P]),
    "ob_create_config": (P, []),
    "ob_pipeline_get_stream_profile_list": (P, [P, INT]),
    "ob_stream_profile_list_get_video_stream_profile": (P, [P, INT, INT, INT, INT]),
    "ob_delete_stream_profile_list": (None, [P]),
    "ob_delete_stream_profile": (None, [P]),
    "ob_config_enable_stream": (None, [P, P]),
    "ob_pipeline_start_with_config": (None, [P, P]),
    "ob_pipeline_get_camera_param": (_CameraParam, [P]),
    "ob_pipeline_wait_for_frameset": (P, [P, U]),
    "ob_frameset_color_frame": (P, [P]),
    "ob_frame_system_time_stamp_us": (U64, [P]),
    "ob_frame_time_stamp_us": (U64, [P]),
    "ob_frame_data": (P, [P]),
    "ob_frame_data_size": (U, [P]),
    "ob_delete_frame": (None, [P]),
    "ob_pipeline_stop": (None, [P]),
    "ob_delete_pipeline": (None, [P]),
    "ob_delete_config": (None, [P]),
}


class ColorCamera:
    """The colour stream of one Orbbec device through SDK v1."""
    def __init__(
        self,
        width=640,
        height=480,
        fps=30,
        sdk_path=None,
        color_controls=None,
        device_pid=None,
        device_serial=None,
    ):
        """Load the SDK, open the selected device at the stream size and rate, and apply colour controls."""
        library = Path(sdk_path) if sdk_path is not None else SDK
        if not library.is_file():
            raise FileNotFoundError(
                "Orbbec SDK v1.10.37 not found: "
                + str(library)
                + "; restore external/OrbbecSDK or set the camera's sdk_path in "
                + "config/camera.yaml"
            )
        self.lib = ct.CDLL(str(library))
        for name, (restype, argtypes) in _SIGNATURES.items():
            function = getattr(self.lib, name)
            function.restype, function.argtypes = restype, argtypes + [ct.POINTER(P)]
        self.lib.ob_error_message.restype, self.lib.ob_error_message.argtypes = ct.c_char_p, [P]
        self.lib.ob_delete_error.restype, self.lib.ob_delete_error.argtypes = None, [P]
        version = []
        for part in ("major", "minor", "patch"):
            function = getattr(self.lib, f"ob_get_{part}_version")
            function.restype, function.argtypes = INT, []
            version.append(str(function()))
        self.sdk_version = ".".join(version)
        self.shape = (height, width)
        self.color_controls = None
        with ExitStack() as resources:
            self._open(resources, width, height, fps, device_pid, device_serial)
            if color_controls is not None:
                self.configure_color(color_controls)
            self._resources = resources.pop_all()

    @contextmanager
    def _handle(self, kind, handle):
        """Release each SDK reference after its last use, including on a failed open."""
        try:
            yield handle
        finally:
            if handle:
                self._call(f"ob_delete_{kind}", handle)

    def configure_color(self, controls):
        """Apply RGB lighting controls and retain actual device readback.

        White balance is in kelvin; other values use SDK device control units.
        """
        with self._handle("device", self._call("ob_pipeline_get_device", self.pipeline)) as device:
            auto_exposure = controls.get("auto_exposure", False)
            self._call("ob_device_set_bool_property", device, COLOR_AUTO_EXPOSURE, auto_exposure)
            if "white_balance" in controls:
                self._call("ob_device_set_bool_property", device, COLOR_AUTO_WHITE_BALANCE, False)
            for name, property_id in COLOR_INT_CONTROLS.items():
                if name in controls and not (auto_exposure and name in ("exposure", "gain")):
                    self._call("ob_device_set_int_property", device, property_id, controls[name])
            self.color_controls = {
                name: self._call("ob_device_get_int_property", device, property_id)
                for name, property_id in COLOR_INT_CONTROLS.items()
            }
            self.color_controls.update(
                auto_exposure=self._call("ob_device_get_bool_property", device, COLOR_AUTO_EXPOSURE),
                auto_white_balance=self._call(
                    "ob_device_get_bool_property", device, COLOR_AUTO_WHITE_BALANCE
                ),
            )

    def _selected_pipeline(self, device_pid, device_serial=None):
        """Open the requested product/serial without opening another connected camera."""
        with ExitStack() as stack:
            context = stack.enter_context(self._handle("context", self._call("ob_create_context")))
            devices = stack.enter_context(self._handle("device_list", self._call("ob_query_device_list", context)))
            candidates = [
                i for i in range(self._call("ob_device_list_device_count", devices))
                if device_pid is None or self._call("ob_device_list_get_device_pid", devices, i) == device_pid
            ]
            verify_serial = False
            if device_serial is not None:
                serials = {i: self._call("ob_device_list_get_device_serial_number", devices, i).decode()
                           for i in candidates}
                # A single DaBai DC1 can report its serial only in the device info.
                verify_serial = device_pid is not None and len(serials) == 1 and not serials[candidates[0]]
                if not verify_serial:
                    candidates = [i for i, serial in serials.items() if serial == device_serial]
            if len(candidates) != 1:
                raise ValueError(f"Expected one camera with USB PID {device_pid!r} and serial {device_serial!r}, "
                                 f"found {len(candidates)}")
            selected = self._call("ob_device_list_get_device", devices, candidates[0])
            device = stack.enter_context(self._handle("device", selected))
            if verify_serial:
                with self._handle("device_info", self._call("ob_device_get_device_info", device)) as info:
                    actual = self._call("ob_device_info_serial_number", info).decode()
                if actual != device_serial:
                    raise ValueError(f"Expected camera serial {device_serial!r}, found {actual!r}")
            return self._call("ob_create_pipeline_with_device", device)

    def _open(self, resources, width, height, fps, device_pid, device_serial):
        """Start one RGB stream and read its factory parameters."""
        # SDK v1 OFF disables the file sink before any context or pipeline can create a log.
        self._call("ob_set_logger_to_file", 5, b"")
        self._call("ob_set_logger_to_console", 3)  # ERROR; worker stderr remains visible.
        config = resources.enter_context(self._handle("config", self._call("ob_create_config")))
        self.pipeline = (
            self._call("ob_create_pipeline")
            if device_pid is None and device_serial is None
            else self._selected_pipeline(device_pid, device_serial)
        )
        resources.callback(self._call, "ob_delete_pipeline", self.pipeline)
        with self._handle("device", self._call("ob_pipeline_get_device", self.pipeline)) as device:
            with self._handle("device_info", self._call("ob_device_get_device_info", device)) as info:
                self.device_info = {
                    key: self._call("ob_device_info_" + key, info).decode()
                    for key in ("name", "serial_number", "firmware_version", "usb_type")
                }
        profiles = self._call("ob_pipeline_get_stream_profile_list", self.pipeline, SENSOR_COLOR)
        with self._handle("stream_profile_list", profiles):
            color = self._call("ob_stream_profile_list_get_video_stream_profile", profiles, width, height,
                               FORMAT_RGB, fps, error_type=ValueError)
            with self._handle("stream_profile", color):
                self._call("ob_config_enable_stream", config, color)
        self._call("ob_pipeline_start_with_config", self.pipeline, config)
        resources.callback(self._call, "ob_pipeline_stop", self.pipeline)
        # Without depth alignment the SDK documents these as its default parameters. Whether they are the colour
        # intrinsics of this stream on the station's devices is not verified; another size is refused here.
        param = self._call("ob_pipeline_get_camera_param", self.pipeline)
        c, d = param.rgbIntrinsic, param.rgbDistortion
        if (c.width, c.height) != (width, height):
            raise ValueError(f"Color intrinsics are for {c.width}x{c.height}, stream is {width}x{height}")
        self.intrinsics = {name: getattr(c, name) for name, _ in _Intrinsic._fields_}
        # ROS plumb_bob / OpenCV order: k1, k2, p1, p2, k3.
        self.distortion = [d.k1, d.k2, d.p1, d.p2, d.k3]

    def _call(self, name, *args, error_type=RuntimeError):
        """Propagate SDK errors, including unsupported stream settings as ValueError."""
        error = P()
        result = getattr(self.lib, name)(*args, ct.byref(error))
        if error.value:
            message = self.lib.ob_error_message(error).decode(errors="replace")
            self.lib.ob_delete_error(error)
            raise error_type(f"{name}: {message}")
        return result

    def read(self, timeout_ms=100):
        """Return owned RGB pixels and host/device timestamps in µs, or None on timeout."""
        frameset = self._call("ob_pipeline_wait_for_frameset", self.pipeline, timeout_ms)
        if not frameset:
            return None
        with self._handle("frame", frameset):
            with self._handle("frame", self._call("ob_frameset_color_frame", frameset)) as color:
                if not color:
                    return None
                size = self._call("ob_frame_data_size", color)
                if size != math.prod(self.shape) * 3:
                    raise ValueError(f"Orbbec frame has {size} bytes, expected RGB for {self.shape}")
                pointer = ct.cast(self._call("ob_frame_data", color), ct.POINTER(ct.c_uint8))
                return {
                    "rgb": np.ctypeslib.as_array(pointer, shape=(*self.shape, 3)).copy(),
                    "color_stamp_us": self._call("ob_frame_system_time_stamp_us", color),
                    "color_device_stamp_us": self._call("ob_frame_time_stamp_us", color),
                }

    def close(self):
        """Stop the stream and release all SDK references."""
        self._resources.close()
        self.pipeline = None


def rotate_180(image, intrinsic, distortion):
    """Turn the picture and its optical parameters together, in either direction."""
    intrinsic["cx"] = intrinsic["width"] - 1 - intrinsic["cx"]
    intrinsic["cy"] = intrinsic["height"] - 1 - intrinsic["cy"]
    distortion[2], distortion[3] = -distortion[2], -distortion[3]
    return image[::-1, ::-1]


def frame_payload(frame, camera, settings, clock_offset, stream_id) -> tuple[np.ndarray, dict]:
    """Return the picture as BGR, turned upright, and its metadata."""
    bgr = frame["rgb"][..., ::-1]  # SDK RGB -> OpenCV BGR
    height, width = bgr.shape[:2]
    intrinsic = dict(camera.intrinsics, width=width, height=height)
    distortion = list(camera.distortion)
    device_info = dict(getattr(camera, "device_info", {}))
    if settings["rotation_deg"] == 180:
        bgr = rotate_180(bgr, intrinsic, distortion)
    meta = dict(
        ok=True,
        sequence=frame["frame_index"],
        camera_id=settings["camera_id"],
        stream_id=stream_id,
        width=width,
        height=height,
        rotation_deg=settings["rotation_deg"],
        frame_id="camera_color_optical_upright" if settings["rotation_deg"] else "camera_color_optical",
        clock="sdk_host_realtime_us",
        device=device_info.get("name", "Orbbec camera") + " RGB",
        device_info=device_info,
        color_controls=camera.color_controls,
        transport=f"Orbbec SDK {getattr(camera, 'sdk_version', 'unknown')} ctypes",
        fps=settings["fps"],
        sdk_timestamp_us=frame["color_stamp_us"],
        device_timestamp_us=frame.get("color_device_stamp_us"),
        received_monotonic_s=frame["color_stamp_us"] / 1e6 + clock_offset,
        calibration=dict(source="Orbbec SDK factory colour intrinsics", rgb=intrinsic, rgb_distortion=distortion),
    )
    return np.ascontiguousarray(bgr), meta


# ---- Frame cache on tmpfs ----


def cache_dir(camera_id: str) -> Path:
    """Return the shared-memory frame cache of one configured camera (config/camera.yaml)."""
    return Path(load("camera")["cameras"][camera_id]["cache"])


def lock_path(camera_id: str) -> Path:
    """Return the lock file that gives one process exclusive use of a camera device."""
    return RUNTIME_DIR / f"camera_{camera_id}.lock"


def publish_shared(data: np.ndarray, metadata: dict, cache_root: Path) -> None:
    """Atomically publish one picture and its capture metadata to the shared ring."""
    cache_root.mkdir(parents=True, exist_ok=True)
    slot = int(metadata["sequence"]) % SLOT_COUNT
    frame_path = cache_root / f"rgb-{slot}.npy"
    temporary_frame = cache_root / f".rgb-{slot}-{os.getpid()}.tmp"
    with temporary_frame.open("wb") as stream:
        np.save(stream, np.ascontiguousarray(data), allow_pickle=False)
    os.replace(temporary_frame, frame_path)

    value = dict(metadata)
    value.update(shared_cache="tmpfs-four-slot", slot=slot, published_monotonic_s=time.monotonic())
    temporary_index = cache_root / f".rgb-{os.getpid()}.json.tmp"
    temporary_index.write_text(json.dumps(value, separators=(",", ":")))
    os.replace(temporary_index, cache_root / "rgb.json")


def read_shared(cache_root: Path, retries: int = 2):
    """Return a coherent ``(BGR picture, metadata)`` snapshot of a camera's cache.

    The index is checked again after loading. A producer advancing during a read causes a short retry instead
    of returning mismatched pixels and metadata.
    """
    index_path = cache_root / "rgb.json"
    last_error = None
    for _ in range(retries):
        try:
            first_text = index_path.read_text()
            metadata = json.loads(first_text)
            data = np.load(cache_root / f"rgb-{int(metadata['slot'])}.npy", allow_pickle=False)
            if index_path.read_text() != first_text:
                continue
            return data, metadata
        except (OSError, ValueError, KeyError) as exc:
            last_error = exc
    raise OSError(f"no coherent shared frame: {last_error}")


# ---- Camera worker loop ----


class CameraStopped(RuntimeError):
    """A camera delivers no more usable frames; its worker can reopen it without affecting the others."""

    def __init__(self, reason: str, published: int):
        """Keep the reason and how many frames were published since the camera was opened."""
        self.published = published
        super().__init__(reason)


def run(settings, stop, camera_factory=ColorCamera):
    """Capture pictures and publish them to the shared cache until interrupted."""
    selection = {key: settings[key] for key in ("device_pid", "device_serial") if key in settings}
    camera = camera_factory(
        settings["width"],
        settings["height"],
        settings["fps"],
        sdk_path=settings["sdk_path"],
        color_controls=settings.get("color_controls"),
        **selection,
    )
    stream_id = uuid.uuid4().hex
    # Convert the SDK host CLOCK_REALTIME stamps without replacing them with publish time.
    clock_offset = time.monotonic() - time.time()
    published = 0
    last_frame = time.monotonic()
    try:
        while not stop.is_set():
            frame = camera.read()
            if frame is not None:
                frame["frame_index"] = published
                bgr, meta = frame_payload(frame, camera, settings, clock_offset, stream_id)
                now = time.monotonic()
                if not 0 <= now - meta["received_monotonic_s"] < MAX_FRAME_AGE_S:
                    raise ValueError("SDK frame timestamp is stale or incompatible with host clock")
                publish_shared(bgr, meta, Path(settings["cache"]))
                published += 1
                last_frame = now
            if time.monotonic() - last_frame > FRAME_TIMEOUT_S:
                raise CameraStopped(f"No picture for {FRAME_TIMEOUT_S:g} s: {published} published", published)
    finally:
        camera.close()
