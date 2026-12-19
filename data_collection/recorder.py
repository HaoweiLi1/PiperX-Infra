"""Append station episodes to a LeRobot dataset, one frame per recording tick.

Inputs are RGB readers with monotonic timestamps and fresh servo telemetry. Each output row pairs measured
radians and jaw metres with the command sent on that tick. Save and close each episode before the next one.
"""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2  # noqa: F401  Load the Conda JPEG library before LeRobot imports Pillow.
import numpy as np
from lerobot.datasets import LeRobotDataset

from src.camera.cameras import CameraViews, Reader, StaleObservation
from src.utils.config import load
from src.utils.dataset import features, validate_layout, view_shapes
from src.utils.paths import ORIGINAL_DIR

ROBOT_TYPES = {False: "piper_x", True: "piper_x_simulated"}  # Simulated arm -> the dataset's robot type.
WRITER_THREADS_PER_VIEW = 4  # Image writer threads per view, as LeRobot's own recorder uses.


def create_dataset(path: Path, fps: int, robot_type: str, shapes: dict, *, name: str | None = None):
    """Create a LeRobot writer for RGB views (height, width in pixels) and the station's state and action."""
    return LeRobotDataset.create(name or path.name, fps, features(shapes), root=path, robot_type=robot_type,
                                 image_writer_threads=WRITER_THREADS_PER_VIEW * len(shapes), video_backend="pyav")


def write_simulation(episodes, fps: int, root: Path = ORIGINAL_DIR) -> Path:
    """Save a new simulated recording in logical time. Each episode yields complete dataset frames in SI units."""
    path = root / load("recording")["datasets"]["simulated"]
    shapes = {view: size for view, (_, size) in view_shapes().items()}
    dataset = create_dataset(path, fps, ROBOT_TYPES[True], shapes)
    try:
        for frames in episodes:
            for frame in frames:
                dataset.add_frame(dict(frame))
            dataset.save_episode()
    finally:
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

    def __init__(self, readers: dict[str, Reader], read_robot: Callable[[], list[dict]], root: Path,
                 settings: dict | None = None):
        """Bind the view readers and the arm reader to the recording and camera settings."""
        self.settings = dict(settings or load("recording"))
        self.views = CameraViews(readers, self.settings)
        self.read_robot, self.root = read_robot, Path(root)
        self.shapes = {view: size for view, (_, size) in self.views.sizes.items()}
        self.fps = self.settings["fps"]
        self.lock = threading.Lock()
        self.dataset = None  # The open LeRobot dataset, from a start until its episode is saved.
        self.episodes: int | None = None  # Episodes of the dataset last opened.
        self.checked: set[Path] = set()  # Only this recorder appends during its lifetime.
        self.failed: str | None = None  # Why no further episode is recorded: a save failed.
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None  # Records the open episode.
        self.finalizer: threading.Thread | None = None  # Encodes and saves the closed episode.
        self.task: str | None = None
        self.frames = 0
        self.last_path: str | None = None
        self.last_error: str | None = None

    def status(self) -> dict:
        """Return the state (idle, recording or finalizing), the dataset, its episode count and the last error."""
        thread, finalizer = self.thread, self.finalizer
        state = ("recording" if thread and thread.is_alive() else
                 "finalizing" if finalizer and finalizer.is_alive() else "idle")
        return dict(state=state, path=self.last_path, error=self.last_error, task=self.task, frames=self.frames,
                    episodes=self.episodes, fps=self.fps,
                    views=dict(self.settings["images"]))

    def _rows(self) -> list[dict]:
        """Return the fresh servo rows that arrived since the last call."""
        return [row for row in self.read_robot() if row.get("fresh")]

    def _frame(self, row: dict, stream: str) -> dict:
        """Return one dataset frame from the newest pictures and one servo row of the control process `stream`.

        Stale data, or a row of another control process, raises ValueError.
        """
        command = row["command"]
        if command["stream_id"] != stream:
            raise StaleObservation("Another control process took over the arm's rows")
        frame = self.views(row["joint_positions_rad"], row["gripper_opening_m"], row["received_monotonic_s"])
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
            if self.status()["state"] != "idle":
                raise ValueError("A recording is open or being saved")
            if self.failed is not None:
                raise ValueError(self.failed)
            rows = self._rows()
            if not rows:
                raise ValueError("No fresh feedback of the arm; start the program that drives it first")
            stream = rows[-1]["command"]["stream_id"]
            self._frame(rows[-1], stream)  # Refuse before a dataset is opened.
            dataset = self._open(rows[-1]["simulation"])
            # Opening the dataset takes time; the first frame is taken after it, when the frame clock starts.
            row = (self._rows() or rows)[-1]
            first = self._frame(row, stream)
            self.task, self.frames, self.last_error = task, 0, None
            self.last_path = str(dataset.root)
            self.stop.clear()
            self.thread = threading.Thread(target=self._record, args=(dataset, row, first, stream), daemon=True,
                                           name="episode-recorder")
            self.thread.start()
            return Path(dataset.root)

    def _record(self, dataset, row: dict, frame: dict, stream: str) -> None:
        """Add one frame per tick until asked to stop; stale data, a late tick or any error discards the episode."""
        start_s = time.monotonic()
        try:
            while True:
                dataset.add_frame(dict(frame, task=self.task))
                self.frames += 1
                wait_s = start_s + self.frames / self.fps - time.monotonic()
                if wait_s < -1 / self.fps:
                    raise StaleObservation(f"Frame {self.frames} started {-1000 * wait_s:.0f} ms late; "
                                           f"this computer does not keep {self.fps} frames per second")
                if self.stop.wait(max(0.0, wait_s)):
                    return
                row = (self._rows() or [row])[-1]
                frame = self._frame(row, stream)
        except Exception as error:
            # A failed camera read once left a prefix that finish() then saved as a complete episode.
            self.last_error = f"Episode discarded: {error}"
            self.frames = 0
            dataset.clear_episode_buffer()
            if not isinstance(error, StaleObservation):
                raise

    def finish(self) -> bool:
        """Close the open episode and save it in the background; return whether one was open."""
        with self.lock:
            thread = self.thread
            if thread is None:
                return False
            self.stop.set()
            thread.join()
            self.thread = None
            if self.frames:
                self.finalizer = threading.Thread(target=self._save, args=(self.dataset,), name="episode-save")
                self.finalizer.start()
            return True

    def _save(self, dataset) -> None:
        """Encode and save the closed episode and close the dataset's files; a failure ends the recording."""
        try:
            dataset.save_episode()
            dataset.finalize()
            self.episodes = dataset.num_episodes
            self.dataset = None
        except Exception as error:
            # LeRobot writes an episode's rows before its videos and its metadata. Observed: after a failure in
            # between, the next episode of the same writer repeated the frame indices.
            self.last_error = f"Episode not saved: {error}"
            self.failed = (f"A save into {dataset.root} failed ({type(error).__name__}: {error}); "
                           "restart the recorder before recording again")
            dataset.clear_episode_buffer()
            raise

    def close(self) -> None:
        """Save an open episode and close the dataset's files."""
        self.finish()
        if self.finalizer is not None:
            self.finalizer.join()
        if self.dataset is not None:
            self.dataset.finalize()
            self.dataset = None
