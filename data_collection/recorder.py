"""Record RGB-D observations and servo commands as LeRobot episodes.

Each image tick pairs six measured joint angles (rad) and jaw opening (m) with the command
sent at the same servo tick. Indexed Arrow files keep native depth codes, camera calibration
and the intervening servo history. All host timestamps use monotonic seconds.
"""

import gc
import json
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import cv2  # Load the Conda JPEG library before LeRobot imports Pillow.
import numpy as np
import yaml
from lerobot.datasets import LeRobotDataset

from src.camera.cameras import CameraViews, Reader, StaleObservation
from src.robot.model import load_calibration
from src.utils.config import load
from src.utils.dataset import DEPTH_LAYOUT, ROBOT_TYPES, depth_path, features, sensor_path, validate_layout, view_shapes
from src.utils.paths import CONFIG_DIR, ORIGINAL_DIR, recording_path

WRITER_THREADS_PER_VIEW = 4  # Match LeRobot's recorder.


# ============================================================================
# Camera calibration, telemetry and depth
# ============================================================================

def station_profile(images: dict, shapes: dict) -> dict:
    """Snapshot the calibration in force when recording starts, including changes applied by the station page."""
    cameras = yaml.safe_load((CONFIG_DIR / "camera.yaml").read_text())["cameras"]
    views = {}
    for view, camera in images.items():
        settings = cameras[camera]
        views[view] = dict(configured_camera_id=camera, mount=settings["mount"], recorded_shape=shapes[view],
                           calibration=settings["calibration"])
    return dict(recorded_at=datetime.now(timezone.utc).isoformat(), cameras=views,
                servo_rate_hz=load("robot")["servo"]["rate_hz"], pose_calibration=load_calibration(),
                tcp_offset=load("robot")["tcp_offset"])


@contextmanager
def sensor_writer(path: Path, station: dict):
    """Index complete sensor readings by episode frame. Keep the calibration once in the Arrow header."""
    import pyarrow as pa

    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema({"sample": pa.string(), "intervening": pa.string()}, metadata={"station": json.dumps(station)})
    options = pa.ipc.IpcWriteOptions(compression="zstd", use_threads=False)
    with pa.ipc.new_file(str(path), schema, options=options) as writer:
        encode = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode

        def write(sample, intervening):
            writer.write_batch(pa.record_batch([[encode(sample)], [encode(intervening)]], schema=schema))

        yield write


@contextmanager
def depth_writer(path: Path, shapes: dict):
    """Write one indexed Arrow batch per LeRobot frame. Zstandard compresses the original uint16 codes."""
    import pyarrow as pa

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {view: pa.binary(height * width * 2) for view, (height, width) in shapes.items()}
    schema = pa.schema({"metadata": pa.string(), **fields}, metadata={"layout": DEPTH_LAYOUT})
    options = pa.ipc.IpcWriteOptions(compression=pa.Codec("zstd", compression_level=1), use_threads=False)
    with pa.ipc.new_file(str(path), schema, options=options) as writer:
        def write(samples):
            meta = {view: info for view, (_, info) in samples.items()}
            columns = [pa.array([json.dumps(meta, separators=(",", ":"))])]
            for view, dtype in fields.items():
                # Bias small differences into the low byte. The high plane then compresses to
                # mostly zeros. Unsigned wraparound makes the transform reversible at depth edges.
                raw = samples[view][0]
                delta = np.empty_like(raw)
                delta[:, 0] = raw[:, 0]
                np.subtract(raw[:, 1:], raw[:, :-1], out=delta[:, 1:])
                delta += 128
                planes = np.empty((2, *raw.shape), dtype=np.uint8)
                cv2.mixChannels([delta.view(np.uint8).reshape(*raw.shape, 2)], planes, [0, 0, 1, 1])
                pixels = pa.py_buffer(planes)
                columns.append(pa.Array.from_buffers(dtype, 1, [None, pixels]))
            writer.write_batch(pa.record_batch(columns, schema=schema))

        yield write


# ============================================================================
# LeRobot datasets and offline episodes
# ============================================================================

def create_dataset(path: Path, fps: int, robot_type: str, shapes: dict, *, name: str | None = None):
    """Create a LeRobot writer for RGB views (height, width in pixels) and the station's state and action."""
    return LeRobotDataset.create(name or path.name, fps, features(shapes), root=path, robot_type=robot_type,
                                 image_writer_threads=WRITER_THREADS_PER_VIEW * len(shapes), video_backend="pyav")


def check_episode(name: str, states, actions, tasks) -> None:
    """ValueError unless all states and actions of the episode `name` are finite and its rows share one task.

    Observed: one NaN command made the mean of a training set NaN, and a label that changed inside an episode
    left a manifest that named only the last one.
    """
    if not np.isfinite([states, actions]).all():
        raise ValueError(f"Non-finite state or action in {name}")
    if len(set(tasks)) > 1:
        raise ValueError(f"More than one task in {name}")


def write_simulation(episodes, fps: int, root: Path = ORIGINAL_DIR) -> Path:
    """Save a new simulated recording in logical time. Each episode yields complete dataset frames in SI units.

    An error discards the episode it occurs in; the episodes before it stay saved.
    """
    path = root / load("recording")["datasets"]["simulated"]
    shapes = {view: size for view, (_, size) in view_shapes().items()}
    dataset = create_dataset(path, fps, ROBOT_TYPES[True], shapes)
    try:
        for frames in episodes:
            for frame in frames:
                dataset.add_frame(dict(frame))
            buffer = dataset.writer.episode_buffer
            check_episode(f"episode {dataset.num_episodes} of {path}", buffer["observation.state"], buffer["action"],
                          buffer["task"])
            dataset.save_episode()
    finally:
        dataset.clear_episode_buffer()  # Removes the temporary pictures of an episode that was not saved.
        dataset.finalize()
    return path


def check_recording(path: Path, info: dict) -> set[Path]:
    """Return the data files of the saved episodes; ValueError when the episode metadata ends before the counts.

    Observed: a recorder killed between LeRobot's save of an episode and the close of its files leaves counts
    that include the episode and metadata that does not; the next recorder appended after the gap, with no
    error, and the dataset could no longer be read.
    """
    import pyarrow.parquet as pq

    columns = ["dataset_to_index", "data/chunk_index", "data/file_index"]
    rows = [row for meta in sorted((path / "meta/episodes").rglob("*.parquet"))
            for row in pq.read_table(meta, columns=columns).to_pylist()]
    frames = rows[-1]["dataset_to_index"] if rows else 0
    if (len(rows), frames) != (info["total_episodes"], info["total_frames"]):
        raise ValueError(f"Incomplete recording at {path}: its metadata covers {len(rows)} episodes and {frames} "
                         f"frames, its counts say {info['total_episodes']} and {info['total_frames']}")
    return {path / info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
            for row in rows}


# ============================================================================
# Live recording
# ============================================================================

class Recorder:
    """Append one episode at a time to the selected recording."""

    def __init__(self, readers: dict[str, Reader], read_robot: Callable[[tuple[str, int] | None], list[dict]],
                 root: Path, settings: dict | None = None):
        """Bind the view readers and the arm reader to the recording and camera settings."""
        self.settings = dict(settings or load("recording"))
        self.views = CameraViews(readers, self.settings)
        self.read_robot, self.root = read_robot, Path(root)
        self.shapes = {view: size for view, (_, size) in self.views.sizes.items()}
        self.depth_shapes = {view: self.views.sizes[view][0] for view in self.settings["depth_views"]}
        self.fps = self.settings["fps"]
        self.lock = threading.Lock()
        self.dataset = None  # The open LeRobot dataset, from a start until its episode is saved.
        self.episodes: int | None = None  # Episodes of the dataset last opened.
        self.checked: set[Path] = set()  # Only this recorder appends during its lifetime.
        self.failed: str | None = None  # Why no further episode is recorded: a save failed.
        self.closed = False  # Set by close(); no episode starts after it.
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None  # Records the open episode.
        self.task: str | None = None
        self.frames = 0
        self.last_path: str | None = None
        self.last_error: str | None = None

    def status(self) -> dict:
        """Return the state (idle, recording or finalizing), the dataset, its episode count and the last error."""
        state = "idle"
        if self.thread and self.thread.is_alive():
            state = "finalizing" if self.stop.is_set() else "recording"
        return dict(state=state, path=self.last_path, error=self.last_error, task=self.task, frames=self.frames,
                    episodes=self.episodes, fps=self.fps,
                    views=dict(self.settings["images"]), depth_views=list(self.depth_shapes))

    def _rows(self, stream=None, sequence=None) -> list[dict]:
        """Start at the latest tick, then drain the same stream in sequence between camera samples."""
        rows = self.read_robot(None if sequence is None else (stream, sequence))
        if rows and not rows[0]["fresh"]:
            raise StaleObservation(rows[0]["error"])
        for offset, row in enumerate(rows, 1):
            if stream is not None and row["command"]["stream_id"] != stream:
                raise StaleObservation("Another control process took over the arm's rows")
            if sequence is not None and row["sequence"] != sequence + offset:
                raise StaleObservation(f"Missing servo tick {sequence + offset}")
        return rows

    def _frame(self, row: dict) -> dict:
        """Pair the newest pictures with the command and feedback from the same servo tick."""
        command = row["command"]
        sensors = dict(sample_monotonic_s=time.monotonic(), arm=row, cameras={})
        frame = self.views(row["joint_positions_rad"], row["gripper_opening_m"], row["received_monotonic_s"],
                           depth_views=self.depth_shapes, cameras=sensors["cameras"])
        frame["sensors"] = sensors
        frame["action"] = np.array([*command["joint_positions_rad"], command["gripper_opening_m"]], np.float32)
        return frame

    def _open(self, simulated: bool, name: str | None):
        """Open the named recording or the configured default for this kind of arm."""
        defaults = self.settings["datasets"]
        default = defaults["simulated" if simulated else "real"]
        if name is None:
            name = default
        path = recording_path(self.root, name)
        if name != default and name in defaults.values():
            raise ValueError(f"{name} is reserved for the other arm type")
        if self.dataset is not None:
            if Path(self.dataset.root) == path and self.dataset.meta.robot_type == ROBOT_TYPES[simulated]:
                return self.dataset
            self.dataset.finalize()
            self.dataset = None
        if (path / "meta/info.json").exists():
            info = json.loads((path / "meta/info.json").read_text())
            shapes = {f"observation.images.{view}": (*shape, 3) for view, shape in self.shapes.items()}
            validate_layout(info, list(shapes), fps=self.fps)
            if info["robot_type"] != ROBOT_TYPES[simulated] or any(
                    tuple(info["features"][key]["shape"]) != shape for key, shape in shapes.items()):
                raise ValueError(f"{path} was recorded with another arm or view size")
            if path not in self.checked:
                check_recording(path, info)
                # A saved or discarded episode leaves no pictures. Observed: LeRobot encoded those of a killed
                # recorder into the next episode's videos, or deleted them when that episode was discarded.
                if any((path / "images").rglob("*.png")):
                    raise ValueError(f"Pictures of an interrupted episode are left in {path / 'images'}; "
                                     "move that folder out of the dataset before recording again")
                self.checked.add(path)
            dataset = LeRobotDataset.resume(name, root=path, video_backend="pyav",
                                            image_writer_threads=WRITER_THREADS_PER_VIEW * len(self.shapes))
        else:
            dataset = create_dataset(path, self.fps, ROBOT_TYPES[simulated], self.shapes)
        self.dataset, self.episodes = dataset, dataset.num_episodes
        return dataset

    def begin(self, task: str, dataset_name: str | None = None) -> Path:
        """Open an episode labelled `task`; every view and the arm must be fresh. Return the dataset's path."""
        with self.lock:
            if self.closed:
                raise ValueError("The recorder is stopping")
            if self.status()["state"] != "idle":
                raise ValueError("A recording is open or being saved")
            if self.failed is not None:
                raise ValueError(self.failed)
            # A full collection paused capture for 74–105 ms and cost an entire episode.
            # Restore the caller's GC setting after the last sample or a failed start.
            collecting = gc.isenabled()
            gc.disable()
            try:
                row = self._rows()[0]
                stream = row["command"]["stream_id"]
                self._frame(row)  # Refuse before a dataset is opened.
                dataset = self._open(row["simulation"], dataset_name)
                self.station = station_profile(self.settings["images"], self.shapes)
                # Opening the dataset takes time. Start the frame clock with a fresh sample.
                first = self._frame(self._rows(stream)[0])
                self.task, self.frames, self.last_error = task, 0, None
                self.last_path = str(dataset.root)
                self.stop.clear()
                self.thread = threading.Thread(target=self._record, args=(dataset, first, stream, collecting),
                                               name="episode-recorder")
                self.thread.start()
            except BaseException:
                if collecting:
                    gc.enable()
                raise
            return Path(dataset.root)

    def _record(self, dataset, frame: dict, stream: str, collecting: bool) -> None:
        """Add one frame per tick until asked to stop; stale data, a late tick or any error discards the episode.

        `collecting` tells whether to turn automatic garbage collection on again once no more samples are taken.
        """
        sensors = sensor_path(Path(dataset.root), self.episodes)
        outputs = [sensors]
        if self.depth_shapes:
            depth = depth_path(Path(dataset.root), self.episodes)
            outputs.append(depth)
        try:
            with ExitStack() as writers:
                write_sensors = writers.enter_context(sensor_writer(sensors.with_suffix(".tmp"), self.station))
                submit_depth = None
                if self.depth_shapes:
                    write_depth = writers.enter_context(depth_writer(depth.with_suffix(".tmp"), self.depth_shapes))
                    worker = writers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth"))
                    submit_depth = partial(worker.submit, write_depth)

                self._sample(dataset, frame, stream, write_sensors, submit_depth)
        except Exception as error:
            # A failed camera read once left a prefix that finish() then saved as a complete episode.
            self.last_error = f"Episode discarded: {error}"
            self.frames = 0
            for output in outputs:
                output.with_suffix(".tmp").unlink(missing_ok=True)
            dataset.clear_episode_buffer()
            if not isinstance(error, StaleObservation):
                raise
            return
        finally:
            if collecting:
                gc.enable()

        try:
            dataset.save_episode()
            dataset.finalize()
            for output in outputs:
                output.with_suffix(".tmp").replace(output)
            self.episodes = dataset.num_episodes
            self.dataset = None
        except (Exception, KeyboardInterrupt) as error:  # An encoder that got SIGINT raises the latter, without text.
            # LeRobot writes an episode's rows before its videos and its metadata. Observed: after a failure in
            # between, the next episode of the same writer repeated the frame indices.
            self.last_error = f"Episode not saved: {str(error) or type(error).__name__}"
            self.failed = (f"A save into {dataset.root} failed ({traceback.format_exception_only(error)[-1].strip()}); "
                           "restart the recorder before recording again")
            dataset.clear_episode_buffer()
            raise

    def _sample(self, dataset, frame: dict, stream: str, write_sensors, submit_depth) -> None:
        """Sample the latest camera slots on the recording clock and drain every servo tick.

        A camera sequence can repeat or skip between reads. Each RGB image and its depth
        share a slot, while the servo sequence determines which commands belong to this frame.
        """
        start_s = time.monotonic()
        pending = None
        while True:
            sample = frame.pop("sensors")
            if submit_depth:
                # One write can overlap the next capture. Waiting here bounds the backlog,
                # so a slow write still counts against this frame's deadline.
                if pending is not None:
                    pending.result()
                pending = submit_depth(frame.pop("depth"))
            dataset.add_frame(dict(frame, task=self.task))
            self.frames += 1
            wait_s = start_s + self.frames / self.fps - time.monotonic()
            if wait_s < -1 / self.fps:
                raise StaleObservation(f"Frame {self.frames} started {-1000 * wait_s:.0f} ms late; "
                                       f"this computer does not keep {self.fps} frames per second")
            self.stop.wait(max(0.0, wait_s))
            arm = sample["arm"]
            with self.lock:
                stopped = self.stop.is_set()
                rows = self._rows(stream, arm["sequence"])
            if stopped:
                # A tick is timestamped before the send and published afterwards. The next tick
                # proves that the last command due at Stop is already in the snapshot.
                while not rows or rows[-1]["command"]["monotonic_s"] <= self.stopped_s:
                    time.sleep(1 / self.station["servo_rate_hz"])
                    rows = self._rows(stream, arm["sequence"])
                write_sensors(sample, [row for row in rows if row["command"]["monotonic_s"] <= self.stopped_s])
                break
            # The next frame owns the newest tick. Repeated observations share a sequence.
            frame = self._frame(rows[-1] if rows else arm)
            write_sensors(sample, rows[:-1])
        if pending is not None:
            pending.result()

    def finish(self) -> bool:
        """Signal the recording worker to finish its last frame and save exactly once."""
        with self.lock:
            if self.thread is None or self.stop.is_set():
                return False
            self.stopped_s = time.monotonic()
            self.stop.set()
            return True

    def close(self) -> None:
        """Refuse further starts, save the open episode and close any writer left by a discarded one."""
        with self.lock:  # A start in progress opens its episode first and is saved below.
            self.closed = True
        self.finish()
        if self.thread is not None:
            self.thread.join()
        if self.dataset is not None:
            self.dataset.finalize()
            self.dataset = None
