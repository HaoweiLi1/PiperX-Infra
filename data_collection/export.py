"""Export a recorded dataset to a training set: chosen episodes at the training rate, split into train and test.

Input: one recorded LeRobot dataset (datasets/original/<name>, layout of src/utils/dataset.py) at its recording
rate. Output under `output`: `train/` and, when test episodes are named, `test/`, each a LeRobot dataset (format
v3.0) with the same views, state, action and task text at `fps`, and `manifest.json`, which names the recording
and where each of its episodes went. A recorded episode goes whole to one split. Frame k of an exported episode
is recorded frame k * stride (stride = recording rate / fps) with its own pictures, measured state (six joint
radians and the jaw opening in metres) and the command the servo sent at that tick, so actions stay absolute
targets. The recording is only read.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.utils.config import load
from src.utils.dataset import TRAINING_SCHEMA, features, validate_layout
from src.utils.jsonio import atomic_write_json

WRITER_THREADS_PER_VIEW = 4  # Image writer threads per view, as the recorder uses.


def export(source: Path, output: Path, fps: int, test_episodes: Sequence[int] = (),
           episodes: Sequence[int] | None = None) -> dict:
    """Write the training set of `episodes` (default: all) of the recording `source` and return its manifest.

    `test_episodes` are the recorded episodes held out as `test/`; the others become `train/`.
    """
    from lerobot.datasets import LeRobotDataset

    from data_collection.recorder import check_recording

    settings = load("recording")
    views = [f"observation.images.{name}" for name in settings["images"]]
    info = json.loads((source / "meta/info.json").read_text())
    validate_layout(info, settings["fps"], views)
    if check_recording(source, info) != set((source / "data").rglob("*.parquet")):
        raise ValueError(f"Uncommitted rows in {source}")
    recording = LeRobotDataset(source.name, root=source)
    stride, remainder = divmod(recording.fps, fps)
    if remainder or not stride:
        raise ValueError(f"{fps} Hz does not divide the recording's {recording.fps} Hz")
    chosen = list(range(recording.num_episodes)) if episodes is None else list(episodes)
    unknown = sorted(set(chosen) - set(range(recording.num_episodes)))
    if unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"Episodes must be distinct episodes of the recording; not recorded: {unknown}")
    held_out = set(test_episodes)
    if not held_out <= set(chosen):
        raise ValueError(f"Test episodes {sorted(held_out - set(chosen))} are not among the exported episodes")
    if not set(chosen) - held_out:
        raise ValueError("The training split must contain at least one episode")
    layout = features({key.rsplit(".", 1)[1]: tuple(recording.features[key]["shape"][:2]) for key in views})
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict = dict(schema=TRAINING_SCHEMA, source=str(source.resolve()), source_fps=recording.fps, fps=fps,
                          stride=stride, robot_type=recording.meta.robot_type, splits={})
    members = {"train": [episode for episode in chosen if episode not in held_out],
               "test": [episode for episode in chosen if episode in held_out]}
    for split, split_episodes in members.items():
        if not split_episodes:
            continue
        dataset = LeRobotDataset.create(f"{output.name}_{split}", fps, layout, root=output / split,
                                        robot_type=recording.meta.robot_type,
                                        image_writer_threads=WRITER_THREADS_PER_VIEW * len(views))
        rows = []
        for episode in split_episodes:
            entry = recording.meta.episodes[episode]
            indices = range(entry["dataset_from_index"], entry["dataset_to_index"], stride)
            for index in indices:
                frame = recording[index]
                pictures = {key: np.ascontiguousarray((frame[key].permute(1, 2, 0) * 255).round().byte().numpy())
                            for key in views}
                dataset.add_frame({**pictures, "observation.state": frame["observation.state"].numpy(),
                                   "action": frame["action"].numpy(), "task": frame["task"]})
            dataset.save_episode()
            rows.append(dict(source_episode=episode, episode=dataset.num_episodes - 1, frames=len(indices),
                             task=frame["task"]))
        dataset.finalize()
        manifest["splits"][split] = rows
    atomic_write_json(output / "manifest.json", manifest)
    return manifest
