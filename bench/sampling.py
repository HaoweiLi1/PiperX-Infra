"""Select training sample starts from measured joint and jaw motion without changing episodes.

Input: a LeRobot training set (joint radians, jaw metres, frames at the dataset rate). Output: an NPZ with
the retained absolute frame indices and a digest of the split, states, indices and settings. Motion and its
lead-in are retained; only the remaining stationary runs are thinned (config/bench.yaml data.sampling).
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from bench.recipe import admit_dataset
from src.utils.config import load


def selected_starts(states: np.ndarray, episodes: np.ndarray, fps: float, options: dict) -> tuple[np.ndarray, dict]:
    """Keep motion, its preceding context, and one in every stationary-stride frames per idle run."""
    transitions = np.abs(np.diff(states, axis=0))
    same_episode = episodes[1:] == episodes[:-1]
    transitions_move = same_episode & (
        (transitions[:, :6].max(axis=1) > options["joint_motion_rad"])
        | (transitions[:, 6] > options["jaw_motion_m"])
    )
    motion = np.zeros(len(states), dtype=bool)
    motion[:-1] |= transitions_move
    motion[1:] |= transitions_move
    context = motion.copy()
    before = round(fps * options["before_motion_seconds"])
    boundaries = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, len(episodes)]
    for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        episode_motion = motion[begin:end]
        starts = np.flatnonzero(episode_motion & ~np.r_[False, episode_motion[:-1]]) + begin
        for start in starts:
            context[max(begin, start - before):start] = True
    idle = ~context
    position = np.arange(len(states))
    idle_starts = idle & (~np.r_[False, idle[:-1]] | np.r_[True, np.diff(episodes) != 0])
    last_start = np.maximum.accumulate(np.where(idle_starts, position, 0))
    keep = context | (idle & ((position - last_start) % options["stationary_stride"] == 0))
    report = {"frames": len(states), "episodes": len(boundaries) - 1, "motion_frames": int(motion.sum()),
              "lead_in_frames": int((context & ~motion).sum()), "stationary_frames": int(idle.sum()),
              "stationary_selected": int((keep & idle).sum()), "selected": int(keep.sum()),
              "fps": fps, "options": options}
    return np.flatnonzero(keep), report


def sampling_inputs(dataset: Path, options: dict) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Bind the sample file to exactly the rows, episode mapping and settings it was computed from."""
    import pyarrow.parquet as pq

    info = admit_dataset(dataset, load("bench")["data"])
    states, episodes, indices = [], [], []
    for path in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["observation.state", "episode_index", "index"])
        states.append(table["observation.state"].combine_chunks().values.to_numpy().reshape(-1, 7))
        episodes.append(table["episode_index"].combine_chunks().to_numpy())
        indices.append(table["index"].combine_chunks().to_numpy())
    state = np.concatenate(states)
    episode = np.concatenate(episodes)
    index = np.concatenate(indices)
    if len(index) != info["total_frames"] or not np.array_equal(index, np.arange(len(index))):
        raise ValueError("Training rows must be complete and in absolute frame-index order")
    digest = hashlib.sha256((dataset.parent / "manifest.json").read_bytes())
    digest.update((dataset / "meta/info.json").read_bytes())
    digest.update(json.dumps(options, sort_keys=True).encode())
    for column in (index, episode, state):
        digest.update(np.ascontiguousarray(column))
    return state, episode, info["fps"], digest.hexdigest()


def build(dataset: Path, output: Path, options: dict) -> dict:
    """Write one index file for a training set and return its motion and sampling counts."""
    state, episode, fps, digest = sampling_inputs(dataset, options)
    chosen, report = selected_starts(state, episode, fps, options)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, indices=chosen, inputs_sha256=np.array(digest),
                        report=np.array(json.dumps(report)))
    return report


def sample_indices(dataset: Path, index_path: Path) -> np.ndarray:
    """Reject a different split, changed rows or changed sampling settings before using the indices."""
    with np.load(index_path, allow_pickle=False) as saved:
        indices = saved["indices"]
        digest = str(saved["inputs_sha256"])
    *_, actual = sampling_inputs(dataset, load("bench")["data"]["sampling"])
    if actual != digest:
        raise ValueError("Sample indices belong to a different training dataset")
    return indices


def install_sampler(trainer, dataset: Path, index_path: Path) -> None:
    """Make LeRobot's seeded, resumable sampler draw only the saved start indices."""
    indices = sample_indices(dataset, index_path)
    parent = trainer.EpisodeAwareSampler

    class SelectedStartSampler(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            allowed = indices
            if self._absolute_to_relative is not None:
                allowed = np.array([self._absolute_to_relative[i] for i in indices
                                    if i in self._absolute_to_relative], dtype=np.int64)
            available = np.array([super(SelectedStartSampler, self)._frame_index(i)
                                  for i in range(self._num_frames)], dtype=np.int64)
            self._selected = available[np.isin(available, allowed)]
            self._num_frames = len(self._selected)
            if not self._num_frames:
                raise ValueError("No selected starts remain in the training split")
            print(f"Training sampler: {self._num_frames} selected starts from {len(available)} frames", flush=True)

        def _frame_index(self, position: int) -> int:
            return int(self._selected[position])

    trainer.EpisodeAwareSampler = SelectedStartSampler
