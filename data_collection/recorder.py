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
pictures and arm values belong together within that bound. A view or the arm going stale, rows of another
control process than the one the episode started with, a tick that starts more than one frame period late, or
any error of the recording thread ends the episode and discards it. Pictures are written as images while
recording and encoded into the videos when the episode is saved, so no frame can be dropped. A saved episode
closes the dataset's files, and the next start opens them again: every saved episode is complete on disk, also
when the service is killed later. After a save that failed the recorder refuses further episodes until it is
restarted. Nothing here commands the robot.
"""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets import LeRobotDataset

from src.camera.camera import read_shared
from src.utils.config import load
from src.utils.dataset import features, validate_layout, view_shapes

Reader = Callable[[], tuple[np.ndarray, float]]
ROBOT_TYPES = {False: "piper_x", True: "piper_x_simulated"}  # Simulated arm -> the dataset's robot type.
WRITER_THREADS_PER_VIEW = 4  # Image writer threads per view, as LeRobot's own recorder uses.


class EpisodeDiscarded(ValueError):
    """The current observation stream cannot supply a complete episode."""


def cache_reader(cache_root: Path) -> Reader:
    """Return a reader of the newest RGB picture in one camera worker's shared cache."""

    def read() -> tuple[np.ndarray, float]:
        """Return the picture as RGB and the host monotonic second it was received."""
        bgr, metadata = read_shared(cache_root)
        if not metadata.get("ok", True):
            raise EpisodeDiscarded(metadata["error"])
        return bgr[..., ::-1], metadata["received_monotonic_s"]

    return read


def check_recording(path: Path, info: dict) -> set[Path]:
    """Verify the committed ranges and return the referenced data files before resume or export."""
    import pyarrow.parquet as pq

    columns = ["episode_index", "dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index"]
    episodes = frames = 0
    files = {}
    for meta in sorted((path / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(meta, columns=columns).to_pylist():
            end = row["dataset_to_index"]
            if row["episode_index"] != episodes or row["dataset_from_index"] != frames or end <= frames:
                raise ValueError(f"Discontinuous episode metadata in {meta} at episode {episodes}")
            data = path / info["data_path"].format(chunk_index=row["data/chunk_index"],
                                                  file_index=row["data/file_index"])
            files.setdefault(data, []).append((episodes, end - frames))
            episodes += 1
            frames = end
    if (episodes, frames) != (info["total_episodes"], info["total_frames"]):
        raise ValueError(f"Incomplete recording at {path}: metadata covers {episodes} episodes and {frames} frames")
    # A failed encode can leave a file beyond the committed range. LeRobot reuses that next file on resume.
    start = 0
    for data, ranges in files.items():
        table = pq.read_table(data, columns=["index", "episode_index"])
        ids, lengths = zip(*ranges, strict=True)
        stop = start + sum(lengths)
        if (not np.array_equal(table["index"].to_numpy(), np.arange(start, stop))
                or not np.array_equal(table["episode_index"].to_numpy(), np.repeat(ids, lengths))):
            raise ValueError(f"Frame indices do not match the committed episodes in {data}")
        start = stop
    return set(files)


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
        self.dataset = None  # The open LeRobot dataset, from a start until its episode is saved.
        self.episodes: int | None = None  # Episodes of the dataset last opened.
        self.checked: set[Path] = set()  # Only this recorder appends during its lifetime.
        self.failed: str | None = None  # Why no further episode is recorded: a save failed.
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None  # Records the open episode.
        self.finalizer: threading.Thread | None = None  # Encodes and saves the closed episode.
        self.stream_id: str | None = None
        self.task: str | None = None
        self.frames = 0
        self.last_path: str | None = None
        self.last_error: str | None = None
        self.timing: dict | None = None

    def status(self) -> dict:
        """Return the state (idle, recording or finalizing), the dataset, its episode count and the last error."""
        thread, finalizer = self.thread, self.finalizer
        state = ("recording" if thread and thread.is_alive() else
                 "finalizing" if finalizer and finalizer.is_alive() else "idle")
        return dict(state=state, stream_id=self.stream_id, path=self.last_path,
                    error=self.last_error, task=self.task, frames=self.frames, timing=self.timing,
                    episodes=self.episodes, fps=self.fps,
                    views=dict(self.settings["images"]))

    def _rows(self) -> list[dict]:
        """Return the fresh servo rows that arrived since the last call."""
        return [row for row in self.read_robot() if row.get("fresh")]

    def _frame(self, row: dict, stream: str) -> tuple[dict, list[float]]:
        """Return the frame and host timestamps of the feedback, command and pictures in seconds.

        Stale data, or a row of another control process, raises ValueError.
        """
        now = time.monotonic()
        if row["command"]["stream_id"] != stream:
            raise EpisodeDiscarded("Another control process took over the arm's rows")
        if now - row["received_monotonic_s"] > self.robot_max_age_s:
            raise EpisodeDiscarded("The arm's feedback is stale")
        stamps = [row["received_monotonic_s"], row["command"]["monotonic_s"]]
        frame: dict = {}
        for view, read in self.readers.items():
            picture, received_s = read()
            stamps.append(received_s)
            if now - received_s > self.picture_max_age_s:
                raise EpisodeDiscarded(f"The {view} view is stale")
            if picture.shape != (*self.sources[view], 3) or picture.dtype != np.uint8:
                raise ValueError(f"The {view} view is not {self.sources[view]} RGB")
            if self.shapes[view] != self.sources[view]:
                picture = cv2.resize(picture, self.shapes[view][::-1], interpolation=cv2.INTER_AREA)
            frame[f"observation.images.{view}"] = np.ascontiguousarray(picture)
        command = row["command"]
        frame["observation.state"] = np.array([*row["joint_positions_rad"], row["gripper_opening_m"]], np.float32)
        frame["action"] = np.array([*command["joint_positions_rad"], command["gripper_opening_m"]], np.float32)
        return frame, stamps

    def _open(self, simulated: bool):
        """Return the dataset of this arm kind opened for one more episode, created on first use."""
        name = self.settings["datasets"]["simulated" if simulated else "real"]
        path = self.root / name
        threads = WRITER_THREADS_PER_VIEW * len(self.readers)
        if self.dataset is not None:
            if Path(self.dataset.root) == path:
                return self.dataset
            self.dataset.finalize()
            self.dataset = None
        if (path / "meta/info.json").exists():
            info = json.loads((path / "meta/info.json").read_text())
            shapes = {f"observation.images.{view}": (*shape, 3) for view, shape in self.shapes.items()}
            validate_layout(info, self.fps, list(shapes))
            if info["robot_type"] != ROBOT_TYPES[simulated] or any(
                    tuple(info["features"][key]["shape"]) != shape for key, shape in shapes.items()):
                raise ValueError(f"{path} was recorded with another arm or view size")
            if path not in self.checked:
                check_recording(path, info)
                self.checked.add(path)
            dataset = LeRobotDataset.resume(name, root=path, image_writer_threads=threads)
        else:
            dataset = LeRobotDataset.create(name, self.fps, features(self.shapes), root=path,
                                            robot_type=ROBOT_TYPES[simulated], image_writer_threads=threads)
        self.dataset, self.episodes = dataset, dataset.num_episodes
        return dataset

    def begin(self, task: str, stream_id: str | None = None) -> Path:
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
            if stream_id is not None and stream_id != stream:
                raise ValueError("The requested control process does not match the current servo stream")
            self._frame(rows[-1], stream)  # Refuse before a dataset is opened.
            dataset = self._open(rows[-1]["simulation"])
            # Opening the dataset takes time; the first frame is taken after it, when the frame clock starts.
            row = (self._rows() or rows)[-1]
            first = self._frame(row, stream)
            self.stream_id = stream
            self.timing = None
            self.task, self.frames, self.last_error = task, 0, None
            self.last_path = str(dataset.root)
            self.stop.clear()
            self.thread = threading.Thread(target=self._record, args=(dataset, row, first, stream), daemon=True,
                                           name="episode-recorder")
            self.thread.start()
            return Path(dataset.root)

    def _record(self, dataset, row: dict, sample: tuple[dict, list[float]], stream: str) -> None:
        """Add one frame per tick until asked to stop; stale data, a late tick or any error discards the episode."""
        timestamps = []
        start_s = time.monotonic()
        try:
            while True:
                frame, stamps = sample
                timestamps.append(stamps)
                dataset.add_frame(dict(frame, task=self.task))
                self.frames += 1
                wait_s = start_s + self.frames / self.fps - time.monotonic()
                if wait_s < -1 / self.fps:
                    raise EpisodeDiscarded(f"Frame {self.frames} started {-1000 * wait_s:.0f} ms late; "
                                     f"this computer does not keep {self.fps} frames per second")
                if self.stop.wait(max(0.0, wait_s)):
                    break
                row = (self._rows() or [row])[-1]
                sample = self._frame(row, stream)
            feedback, command, *pictures = np.asarray(timestamps).T
            self.timing = dict(
                max_command_feedback_ms=float(np.max(np.abs(command - feedback)) * 1000),
                views={name: dict(repeated=int(np.count_nonzero(np.diff(stamps) == 0)),
                                  max_picture_feedback_ms=float(np.max(np.abs(stamps - feedback)) * 1000))
                       for name, stamps in zip(self.readers, pictures, strict=True)},
            )
        except Exception as error:
            # A failed camera read once left a prefix that finish() then saved as a complete episode.
            self.last_error = f"Episode discarded: {error}"
            self.frames = 0
            dataset.clear_episode_buffer()
            if not isinstance(error, EpisodeDiscarded):
                raise

    def finish(self, stream_id: str | None = None) -> bool:
        """Close the open episode and save it in the background; return whether one was open."""
        with self.lock:
            thread = self.thread
            if thread is None:
                return False
            if stream_id is not None and stream_id != self.stream_id:
                raise ValueError("This episode belongs to another control process")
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
