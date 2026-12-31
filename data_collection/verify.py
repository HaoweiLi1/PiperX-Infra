"""Read a closed station recording once. Match LeRobot rows, RGB presentation times, depth and servo ticks."""

import json
from itertools import chain
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from data_collection.quality import CaptureQuality
from src.utils.dataset import depth_frames, depth_path, read_sensors, sensor_intervals, sensor_path, validate_layout


def rows(path):
    """Stream Parquet rows in file order, including files shared by multiple episodes."""
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches():
            yield from batch.to_pylist()


def check_video(path, shape, fps, frames):
    with av.open(str(path)) as video:
        count = 0
        for image in video.decode(video=0):
            if (image.is_corrupt or [image.height, image.width, 3] != shape
                    or round(image.pts * image.time_base * fps) != count):
                raise ValueError(f"{path}, frame {count}: corrupt RGB, size or presentation time")
            count += 1
        if count != frames:
            raise ValueError(f"{path}: decoded {count} frames, expected {frames}")


def check_tick(arm, last, where):
    cmd = arm["command"]
    if cmd["sequence"] != arm["sequence"]:
        raise ValueError(f"{where}: command sequence differs at tick {arm['sequence']}")
    if last and (arm["sequence"] != last["sequence"] + 1 or cmd["stream_id"] != last["command"]["stream_id"]
                 or cmd["monotonic_s"] <= last["command"]["monotonic_s"]):
        raise ValueError(f"{where}: discontinuous servo sequence at {arm['sequence']}")
    for row in (arm, cmd):
        values = [*row["joint_positions_rad"], row["gripper_opening_m"]]
        if len(values) != 7 or not np.isfinite(values).all():
            raise ValueError(f"{where}: invalid arm or command at tick {arm['sequence']}")
    for key in ("joint_velocities_rad_s", "joint_efforts_nm"):
        if arm[key] is not None and (len(arm[key]) != 6 or not np.isfinite(arm[key]).all()):
            raise ValueError(f"{where}: invalid {key} at tick {arm['sequence']}")


def check_episode(root, episode, data, views, fps, tasks, files):
    index = episode["episode_index"]
    files.add(sensor_path(root, index))
    cameras = read_sensors(root, index, 0)["cameras"]
    if {key: value["recorded_shape"] for key, value in cameras.items()} != views:
        raise ValueError(f"episode {index}: recorded camera shapes differ from RGB videos")
    samples = sensor_intervals(root, index)
    depth = None
    last = anchor = None
    quality = CaptureQuality()
    ticks = 0
    unavailable = dict.fromkeys(("joint_velocities_rad_s", "joint_efforts_nm", "gripper_force_n"), 0)
    for i in range(episode["length"]):
        where = f"episode {index}, frame {i}"
        row = next(data, None)
        if (row is None or row["index"] != episode["dataset_from_index"] + i or row["frame_index"] != i
                or row["episode_index"] != index or round(row["timestamp"] * fps) != i
                or [tasks[row["task_index"]]] != episode["tasks"]):
            raise ValueError(f"{where}: wrong or missing Parquet row")
        interval = next(samples, None)
        if interval is None:
            raise ValueError(f"{where}: missing sensors")
        sample, between = interval
        cameras, arm = sample["cameras"], sample["arm"]
        if cameras.keys() != views.keys():
            raise ValueError(f"{where}: camera set differs from RGB videos")
        for key, source in (("observation.state", arm), ("action", arm["command"])):
            values = np.array([*source["joint_positions_rad"], source["gripper_opening_m"]], np.float32)
            if not np.array_equal(values, row[key]):
                raise ValueError(f"{where}: {key} differs from telemetry")
        # Two images may share the same anchor when no servo tick arrived between them.
        interval_ticks = between if arm == anchor else chain([arm], between)
        for tick in interval_ticks:
            check_tick(tick, last, where)
            for field in unavailable:
                unavailable[field] += tick[field] is None
            last = tick
            ticks += 1
        anchor = arm
        paired = {v for v, c in cameras.items() if "depth_monotonic_s" in c}
        if i == 0 and paired:
            files.add(depth_path(root, index))
            depth = depth_frames(root, index)
        images = next(depth, {}) if depth else {}
        if images.keys() != paired:
            raise ValueError(f"{where}: missing or unexpected depth")
        for view, (_, meta) in images.items():
            if meta["scale_mm"] <= 0 or any(cameras[view][k] != v for k, v in meta.items()):
                raise ValueError(f"{where}: {view} depth metadata differs from sensors")
        quality.add(sample)
    if next(samples, None) or (depth and next(depth, None)):
        raise ValueError(f"episode {index}: extra sensor or depth frames")
    return dict(episode=index, ticks=ticks, unavailable=unavailable, **quality.summary())


def verify(root: Path) -> list[dict]:
    """Verify a station dataset using its own recorded rates and view layout, independent of today's config."""
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    keys = [k for k in info["features"] if k.startswith("observation.images.")]
    validate_layout(info, keys)
    views = {key.split(".")[-1]: info["features"][key]["shape"][:2] for key in keys}
    tasks = {row["task_index"]: row["task"] for row in rows(root / "meta/tasks.parquet")}
    episodes = chain.from_iterable(rows(p) for p in sorted((root / "meta/episodes").rglob("*.parquet")))
    reports, files, videos = [], set(), {}
    offset = 0
    current = None
    data = iter(())
    for index, episode in enumerate(episodes):
        length = episode["length"]
        if (episode["episode_index"] != index or length <= 0 or episode["dataset_from_index"] != offset
                or episode["dataset_to_index"] != offset + length):
            raise ValueError(f"episode {index}: inconsistent frame range")
        path = root / info["data_path"].format(chunk_index=episode["data/chunk_index"],
                                              file_index=episode["data/file_index"])
        if path != current:
            if next(data, None):
                raise ValueError(f"{current}: extra Parquet rows")
            files.add(path)
            data = rows(path)
            current = path
        for key in keys:
            prefix = f"videos/{key}/"
            path = root / info["video_path"].format(video_key=key, chunk_index=episode[prefix + "chunk_index"],
                                                    file_index=episode[prefix + "file_index"])
            start = videos.get(path, (0, None))[0]
            if (round(episode[prefix + "from_timestamp"] * fps) != start
                    or round(episode[prefix + "to_timestamp"] * fps) != start + length):
                raise ValueError(f"episode {index}: wrong span in {path}")
            videos[path] = start + length, info["features"][key]["shape"]
        reports.append(check_episode(root, episode, data, views, fps, tasks, files))
        offset += length
    if len(reports) != info["total_episodes"] or offset != info["total_frames"] or next(data, None):
        raise ValueError("Episode or frame totals disagree")
    for path, (frames, shape) in videos.items():
        check_video(path, shape, fps, frames)
    for folder in ("data", "videos", "sensors", "depth", "images"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and path not in files and path not in videos:
                raise ValueError(f"Unreferenced recording file: {path}")
    return reports
