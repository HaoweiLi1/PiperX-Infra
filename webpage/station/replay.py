"""Read saved LeRobot episodes on demand. Serve original MP4 ranges, frame indices and metric depth previews."""

import json

from flask import abort, jsonify, make_response, send_file, url_for

from src.utils.dataset import depth_views, read_depth, read_sensors, sensor_intervals, sensor_path, servo_origin
from src.utils.paths import ORIGINAL_DIR, recording_path


def dataset(name):
    """Resolve a named LeRobot recording, including the original real and simulated directories."""
    try:
        root = recording_path(ORIGINAL_DIR, name)
    except ValueError:
        abort(404)
    if not root.is_dir():
        abort(make_response(jsonify(ok=False, error="Unknown dataset"), 404))
    return root


def episode_row(root, index, keys):
    """Read only the location columns, newest metadata shard first."""
    from pyarrow.parquet import ParquetFile

    columns = ["episode_index", "tasks", "length"]
    for key in keys:
        columns.extend(f"videos/{key}/{field}" for field in ("chunk_index", "file_index", "from_timestamp"))
    for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"), reverse=True):
        with ParquetFile(path) as file:
            rows = file.read(columns=columns)
        indices = rows["episode_index"].to_pylist()
        if index in indices:
            return rows.slice(indices.index(index), 1).to_pylist()[0]
    abort(make_response(jsonify(ok=False, error="Episode not found"), 404))


def install_replay_routes(app, depth_preview):
    """Expose completed episodes without importing the training or recording stack."""
    @app.get("/episodes")
    def datasets():
        counts = {}
        for info in sorted(ORIGINAL_DIR.glob("*/meta/info.json")):
            counts[info.parents[1].name] = json.loads(info.read_text())["total_episodes"]
        return jsonify(ok=True, datasets=counts)

    @app.get("/episodes/<name>/<int:index>")
    def episode(name, index):
        root = dataset(name)
        info = json.loads((root / "meta/info.json").read_text())
        keys = [k for k in info["features"] if k.startswith("observation.images.")]
        row = episode_row(root, index, keys)
        videos = {}
        for key in keys:
            view = key.split(".")[-1]
            base = f"videos/{key}/"
            chunk, file = row[base + "chunk_index"], row[base + "file_index"]
            url = url_for("video", name=name, view=view, chunk=chunk, file=file)
            videos[view] = dict(url=url, start_s=row[base + "from_timestamp"])
        depth = depth_views(root, index)
        sensors = sensor_path(root, index).is_file()
        return jsonify(ok=True, fps=info["fps"], frames=row["length"], task=row["tasks"][0],
                       videos=videos, depth_views=depth, sensors=sensors,
                       origin_s=servo_origin(root, index) if sensors else None,
                       robot_type=info.get("robot_type"))

    @app.get("/episodes/<name>/<int:index>/sensors/<int:frame>")
    def sensors(name, index, frame):
        return jsonify(ok=True, sample=read_sensors(dataset(name), index, frame))

    @app.get("/episodes/<name>/<int:index>/timeline/<int:start>/<int:stop>")
    def timeline(name, index, start, stop):
        """Group ticks by their owning image. Omit camera and calibration data already served by /sensors."""
        def reading(row):
            command = row["command"]
            return dict(sequence=row["sequence"], joint_positions_rad=row["joint_positions_rad"],
                        joint_velocities_rad_s=row["joint_velocities_rad_s"], joint_efforts_nm=row["joint_efforts_nm"],
                        gripper_opening_m=row["gripper_opening_m"], gripper_force_n=row["gripper_force_n"],
                        command={k: command[k] for k in ("monotonic_s", "joint_positions_rad",
                                                         "target_joint_positions_rad", "gripper_opening_m",
                                                         "target_gripper_opening_m")})

        groups = [[reading(sample["arm"]), *map(reading, between)]
                  for sample, between in sensor_intervals(dataset(name), index, start, stop)]
        return jsonify(ok=True, groups=groups)

    @app.get("/videos/<name>/<view>/<int:chunk>/<int:file>")
    def video(name, view, chunk, file):
        root = dataset(name)
        info = json.loads((root / "meta/info.json").read_text())
        path = info["video_path"].format(video_key="observation.images." + view, chunk_index=chunk, file_index=file)
        return send_file(root / path, conditional=True)

    @app.get("/episodes/<name>/<int:index>/depth/<view>/<int:frame>")
    def depth(name, index, view, frame):
        raw, metadata = read_depth(dataset(name), index, frame, view=view)[view]
        return depth_preview(raw, metadata)
