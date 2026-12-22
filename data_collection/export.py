"""Export a read-only LeRobot recording at an integer stride, preserving absolute radian/metre actions.

Each selected episode goes into one split. The manifest identifies the source, native rate, action semantics
and the recorded episode behind each train or test episode.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import cv2  # noqa: F401  Load the Conda JPEG library before LeRobot imports Pillow.
import numpy as np
from lerobot.datasets import LeRobotDataset

from data_collection.recorder import check_episode, check_recording, create_dataset
from src.utils.config import load
from src.utils.dataset import ACTION_SOURCES, TRAINING_SCHEMA, validate_layout
from src.utils.paths import atomic_write_json


def export(source: Path, output: Path, fps: int, test_episodes: Sequence[int] = (),
           episodes: Sequence[int] | None = None, *, action_source: str) -> dict:
    """Write the training set of `episodes` (default: all) of the recording `source` and return its manifest.

    `test_episodes` are the recorded episodes held out as `test/`; the others become `train/`. `action_source`
    declares what the recorded `action` is, one of ACTION_SOURCES: the recording itself does not say.
    """
    views = [f"observation.images.{name}" for name in load("recording")["images"]]
    info = json.loads((source / "meta/info.json").read_text())
    validate_layout(info, views)
    if action_source not in ACTION_SOURCES:
        raise ValueError(f"Specify one of {ACTION_SOURCES} for action_source")
    if check_recording(source, info) != set((source / "data").rglob("*.parquet")):
        raise ValueError(f"Uncommitted rows in {source}")
    if fps <= 0 or info["fps"] <= 0 or info["fps"] % fps:
        raise ValueError(f"{fps} Hz does not divide the recording's {info['fps']} Hz")
    stride = int(info["fps"] / fps)
    recording = LeRobotDataset(source.name, root=source, video_backend="pyav")
    available = range(recording.num_episodes)
    chosen = list(available if episodes is None else episodes)
    unknown = sorted(set(chosen).difference(available))
    if unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"Episodes must be distinct episodes of the recording; not recorded: {unknown}")
    held_out = set(test_episodes)
    if not held_out <= set(chosen):
        raise ValueError(f"Test episodes {sorted(held_out - set(chosen))} are not among the exported episodes")
    if not set(chosen) - held_out:
        raise ValueError("The training split must contain at least one episode")
    values = recording.hf_dataset.with_format("numpy", columns=["observation.state", "action", "task_index"])
    for episode in chosen:  # Every recorded row, also those the stride skips.
        entry = recording.meta.episodes[episode]
        rows = values[entry["dataset_from_index"]:entry["dataset_to_index"]]
        check_episode(f"episode {episode} of {source}", rows["observation.state"], rows["action"], rows["task_index"])
    shapes = {key.rsplit(".", 1)[1]: tuple(recording.features[key]["shape"][:2]) for key in views}
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict = dict(schema=TRAINING_SCHEMA, source=str(source.resolve()), source_fps=recording.fps, fps=fps,
                          stride=stride, robot_type=recording.meta.robot_type, action_source=action_source, splits={})
    members = {"train": [episode for episode in chosen if episode not in held_out],
               "test": [episode for episode in chosen if episode in held_out]}
    for split, split_episodes in members.items():
        if not split_episodes:
            continue
        dataset = create_dataset(output / split, fps, recording.meta.robot_type, shapes, name=f"{output.name}_{split}")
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
