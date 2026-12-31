"""Append station episodes to a LeRobot dataset, one frame per recording tick.

Inputs are RGB or RGB-D readers with monotonic timestamps and fresh servo telemetry. Each output row pairs measured
radians and jaw metres with the command sent on that tick. Save and close each episode before the next one.
"""

import gc
import json
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path

import cv2  # noqa: F401  Load the Conda JPEG library before LeRobot imports Pillow.
import numpy as np
from lerobot.datasets import LeRobotDataset

from src.camera.cameras import CameraViews, Reader, StaleObservation
from src.utils.config import load
from src.utils.dataset import ROBOT_TYPES, depth_path, features, validate_layout, view_shapes
from src.utils.paths import ORIGINAL_DIR

WRITER_THREADS_PER_VIEW = 4  # Image writer threads per view, as LeRobot's own recorder uses.


@contextmanager
def depth_writer(path: Path, shapes: dict):
    """Write one indexed Arrow batch per LeRobot frame. Zstandard compresses the original uint16 codes."""
    import pyarrow as pa

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {view: pa.binary(height * width * 2) for view, (height, width) in shapes.items()}
    schema = pa.schema({"metadata": pa.string(), **fields}, metadata={"layout": "uint16, low then high byte planes"})
    options = pa.ipc.IpcWriteOptions(compression=pa.Codec("zstd", compression_level=1))
    with pa.ipc.new_file(str(path), schema, options=options) as writer:
        def write(samples):
            meta = {view: info for view, (_, info) in samples.items()}
            columns = [pa.array([json.dumps(meta, separators=(",", ":"))])]
            for view, dtype in fields.items():
                # Adjacent depths often share their high byte. Grouping it improves both ratio and throughput.
                planes = samples[view][0].view(np.uint8).reshape(-1, 2).T.copy()
                pixels = pa.py_buffer(planes)
                columns.append(pa.Array.from_buffers(dtype, 1, [None, pixels]))
            writer.write_batch(pa.record_batch(columns, schema=schema))

        yield write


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


class Recorder:
    """Open and close episodes of one dataset; one episode at a time."""

    def __init__(self, readers: dict[str, Reader], read_robot: Callable[[], dict], root: Path,
                 settings: dict | None = None):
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

    def _row(self) -> dict:
        """Read the latest sample. An unavailable source cannot contribute a frame."""
        row = self.read_robot()
        if not row["fresh"]:
            raise StaleObservation(row["error"])
        return row

    def _frame(self, row: dict, stream: str) -> dict:
        """Return one dataset frame from the newest pictures and one servo row of the control process `stream`.

        Stale data, or a row of another control process, raises ValueError.
        """
        command = row["command"]
        if command["stream_id"] != stream:
            raise StaleObservation("Another control process took over the arm's rows")
        frame = self.views(row["joint_positions_rad"], row["gripper_opening_m"], row["received_monotonic_s"],
                           depth_views=self.depth_shapes)
        frame["action"] = np.array([*command["joint_positions_rad"], command["gripper_opening_m"]], np.float32)
        return frame

    def _open(self, simulated: bool):
        """Return the dataset of this arm kind opened for one more episode, created on first use."""
        name = self.settings["datasets"]["simulated" if simulated else "real"]
        path = self.root / name
        if self.dataset is not None:
            if Path(self.dataset.root) == path:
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

    def begin(self, task: str) -> Path:
        """Open an episode labelled `task`; every view and the arm must be fresh. Return the dataset's path."""
        with self.lock:
            if self.closed:
                raise ValueError("The recorder is stopping")
            if self.status()["state"] != "idle":
                raise ValueError("A recording is open or being saved")
            if self.failed is not None:
                raise ValueError(self.failed)
            # Observed: an automatic full garbage collection stops every thread for 74 to 105 ms, which refused a
            # start or discarded the episode. None runs while samples are taken; _record ends the pause.
            collecting = gc.isenabled()
            gc.disable()
            try:
                row = self._row()
                stream = row["command"]["stream_id"]
                self._frame(row, stream)  # Refuse before a dataset is opened.
                dataset = self._open(row["simulation"])
                # Opening the dataset takes time. Start the frame clock with a fresh sample.
                first = self._frame(self._row(), stream)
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
        if self.depth_shapes:
            output = depth_path(Path(dataset.root), self.episodes)
            temporary = output.with_suffix(".tmp")
        try:
            with depth_writer(temporary, self.depth_shapes) if self.depth_shapes else nullcontext() as write_depth:
                self._sample(dataset, frame, stream, write_depth)
        except Exception as error:
            # A failed camera read once left a prefix that finish() then saved as a complete episode.
            self.last_error = f"Episode discarded: {error}"
            self.frames = 0
            if self.depth_shapes:
                temporary.unlink(missing_ok=True)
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
            if self.depth_shapes:
                temporary.replace(output)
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

    def _sample(self, dataset, frame: dict, stream: str, write_depth) -> None:
        """Use one tick and one cache read for the RGB, optional depth and arm data."""
        start_s = time.monotonic()
        while True:
            if write_depth:
                write_depth(frame.pop("depth"))
            dataset.add_frame(dict(frame, task=self.task))
            self.frames += 1
            wait_s = start_s + self.frames / self.fps - time.monotonic()
            if wait_s < -1 / self.fps:
                raise StaleObservation(f"Frame {self.frames} started {-1000 * wait_s:.0f} ms late; "
                                       f"this computer does not keep {self.fps} frames per second")
            if self.stop.wait(max(0.0, wait_s)):
                break
            frame = self._frame(self._row(), stream)

    def finish(self) -> bool:
        """Signal the recording worker to finish its last frame and save exactly once."""
        with self.lock:
            if self.thread is None or self.stop.is_set():
                return False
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
