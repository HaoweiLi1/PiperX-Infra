"""Record episodes into one LeRobot dataset (format v3.0): the RGB views, the arm's measured state and its command.

Inputs: one reader per recorded view, ``read() -> (rgb uint8 HxWx3, received_monotonic_s)`` of the camera's newest
picture (``cache_reader`` reads a camera worker's shared cache), and ``read_robot()`` returning the servo rows
that arrived since its last call (``robot_source.RobotSource()``). Output: the dataset ``<root>/<name>``, where
`name` is `datasets.real` or `datasets.simulated` of config/recording.yaml by the arm the servo drives; every
start and stop adds one episode. One frame per tick of `fps`:

    observation.images.<view>   the view's newest RGB picture, scaled down to `width_px` when wider (video)
    observation.state           six measured joint angles, rad, and the measured jaw opening, m
    action                      the six joint angles, rad, and the jaw opening, m, the servo sent at that tick
    task                        the label the episode was started with

Frame times are the tick index over `fps`, as in every LeRobot dataset; the pictures and the arm row of a tick
are the newest ones at that tick and none is older than `max_age_s` of the recording settings, so a frame's
pictures and arm values belong together within that bound. A view or the arm going stale, or a tick that starts
more than one frame period late, ends the episode and discards it. Pictures
are written as images while recording and encoded into the videos when the episode is saved, so no frame can
be dropped. Nothing here commands the robot.
"""

import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets import LeRobotDataset

from src.camera.camera import read_shared
from src.utils.config import load
from src.utils.dataset import features, view_shapes

Reader = Callable[[], tuple[np.ndarray, float]]
ROBOT_TYPES = {False: "piper_x", True: "piper_x_simulated"}  # Simulated arm -> the dataset's robot type.
WRITER_THREADS_PER_VIEW = 4  # Image writer threads per view, as LeRobot's own recorder uses.


def cache_reader(cache_root: Path) -> Reader:
    """Return a reader of the newest RGB picture in one camera worker's shared cache."""

    def read() -> tuple[np.ndarray, float]:
        """Return the picture as RGB and the host monotonic second it was received."""
        bgr, metadata = read_shared(cache_root)
        if not metadata.get("ok", True):
            raise ValueError(metadata["error"])
        return bgr[..., ::-1], metadata["received_monotonic_s"]

    return read


class Recorder:
    """Open and close episodes of one dataset; one episode at a time."""

    def __init__(self, readers: dict[str, Reader], read_robot: Callable[[], list[dict]], root: Path,
                 settings: dict | None = None):
        """Bind the view readers and the arm reader to the recording and camera settings."""
        self.settings = dict(settings or load("recording"))
        if set(readers) != set(self.settings["images"]):
            raise ValueError("The readers must be the views of recording.images")
        self.readers, self.read_robot, self.root = readers, read_robot, Path(root)
        shapes = view_shapes(self.settings)
        self.sources = {view: shape[0] for view, shape in shapes.items()}  # Camera (height, width), pixels.
        self.shapes = {view: shape[1] for view, shape in shapes.items()}  # Recorded (height, width), pixels.
        self.fps = self.settings["fps"]
        self.picture_max_age_s = self.settings["max_age_s"]["picture"]
        self.robot_max_age_s = self.settings["max_age_s"]["arm"]
        self.lock = threading.Lock()
        self.dataset = None  # The open LeRobot dataset; it changes only when the arm kind changes.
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
                    episodes=self.dataset.num_episodes if self.dataset is not None else None, fps=self.fps,
                    views=dict(self.settings["images"]))

    def _frame(self, row: dict) -> dict:
        """Return one dataset frame from the newest pictures and one servo row; stale data raises ValueError."""
        now = time.monotonic()
        if now - row["received_monotonic_s"] > self.robot_max_age_s:
            raise ValueError("The arm's feedback is stale")
        frame: dict = {}
        for view, read in self.readers.items():
            picture, received_s = read()
            if now - received_s > self.picture_max_age_s:
                raise ValueError(f"The {view} view is stale")
            if picture.shape != (*self.sources[view], 3) or picture.dtype != np.uint8:
                raise ValueError(f"The {view} view is not {self.sources[view]} RGB")
            if self.shapes[view] != self.sources[view]:
                picture = cv2.resize(picture, self.shapes[view][::-1], interpolation=cv2.INTER_AREA)
            frame[f"observation.images.{view}"] = np.ascontiguousarray(picture)
        command = row["command"]
        frame["observation.state"] = np.array([*row["joint_positions_rad"], row["gripper_opening_m"]], np.float32)
        frame["action"] = np.array([*command["joint_positions_rad"], command["gripper_opening_m"]], np.float32)
        return frame

    def _open(self, simulated: bool):
        """Return the dataset of this arm kind, created on first use and appended to afterwards."""
        name = self.settings["datasets"]["simulated" if simulated else "real"]
        path = self.root / name
        threads = WRITER_THREADS_PER_VIEW * len(self.readers)
        if self.dataset is not None:
            if Path(self.dataset.root) == path:
                return self.dataset
            self.dataset.finalize()
        if (path / "meta/info.json").exists():
            dataset = LeRobotDataset.resume(name, root=path, image_writer_threads=threads)
            if (dataset.meta.robot_type != ROBOT_TYPES[simulated] or dataset.fps != self.fps
                    or {key: tuple(value["shape"]) for key, value in dataset.features.items()
                        if key.startswith("observation.images.")}
                    != {f"observation.images.{view}": (*shape, 3) for view, shape in self.shapes.items()}):
                raise ValueError(f"{path} was recorded with another arm, rate or set of views")
        else:
            dataset = LeRobotDataset.create(name, self.fps, features(self.shapes), root=path,
                                            robot_type=ROBOT_TYPES[simulated], image_writer_threads=threads)
        self.dataset = dataset
        return dataset

    def begin(self, task: str) -> Path:
        """Open an episode labelled `task`; every view and the arm must be fresh. Return the dataset's path."""
        with self.lock:
            if self.status()["state"] != "idle":
                raise ValueError("A recording is open or being saved")
            rows = [row for row in self.read_robot() if row.get("fresh")]
            if not rows:
                raise ValueError("No fresh feedback of the arm; start the program that drives it first")
            first = self._frame(rows[-1])
            dataset = self._open(rows[-1]["simulation"])
            self.task, self.frames, self.last_error = task, 0, None
            self.last_path = str(dataset.root)
            self.stop.clear()
            self.thread = threading.Thread(target=self._record, args=(dataset, rows[-1], first), daemon=True,
                                           name="episode-recorder")
            self.thread.start()
            return Path(dataset.root)

    def _record(self, dataset, row: dict, frame: dict) -> None:
        """Add one frame per tick until asked to stop; stale data or a late tick discards the episode."""
        start_s = time.monotonic()
        try:
            while True:
                dataset.add_frame(dict(frame, task=self.task))
                self.frames += 1
                wait_s = start_s + self.frames / self.fps - time.monotonic()
                if wait_s < -1 / self.fps:
                    raise ValueError(f"Frame {self.frames} started {-1000 * wait_s:.0f} ms late; "
                                     f"this computer does not keep {self.fps} frames per second")
                if self.stop.wait(max(0.0, wait_s)):
                    return
                rows = [new for new in self.read_robot() if new.get("fresh")]
                row = rows[-1] if rows else row
                frame = self._frame(row)
        except ValueError as error:
            self.last_error = f"Episode discarded: {error}"
            dataset.clear_episode_buffer()
            self.frames = 0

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
        """Encode and save the closed episode; a failure is kept for the status instead of ending in a thread."""
        try:
            dataset.save_episode()
        except Exception as error:  # Whatever the writer raises must reach the operator.
            self.last_error = f"Episode not saved: {error}"
            dataset.clear_episode_buffer()

    def close(self) -> None:
        """Save an open episode and close the dataset's files."""
        self.finish()
        if self.finalizer is not None:
            self.finalizer.join()
        if self.dataset is not None:
            self.dataset.finalize()
            self.dataset = None
