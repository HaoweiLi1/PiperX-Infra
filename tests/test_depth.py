"""Registered SDK depth through the shared camera cache and lossless per-episode storage, without devices."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.camera.camera import ColorCamera, frame_payload, publish_shared, read_shared
from src.camera.cameras import CameraViews, StaleObservation, cache_readers
from src.utils.config import load
from src.utils.dataset import depth_path, depth_views, read_depth, read_sensors, sensor_path


def test_sdk_preserves_depth_codes_and_scale_and_releases_both_frames():
    camera = ColorCamera.__new__(ColorCamera)
    camera.shape, camera.pipeline, camera.depth_pairing = (2, 2), 1, "device"
    pixels = {3: np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
              4: np.array([[0, 1], [12345, 65535]], dtype=np.uint16)}
    released = []

    def call(name, *args):
        if name == "ob_frame_data":
            return pixels[args[0]].ctypes.data
        if name == "ob_frame_data_size":
            return pixels[args[0]].nbytes
        if name == "ob_delete_frame":
            return released.append(args[0])
        return {"ob_frame_index": 700 + args[0], "ob_pipeline_wait_for_frameset": 2,
                "ob_frameset_color_frame": 3, "ob_frameset_depth_frame": 4,
                "ob_depth_frame_get_value_scale": 0.1, "ob_frame_time_stamp_us": args[0] * 100,
                "ob_frame_system_time_stamp_us": 1000 + args[0]}[name]

    camera._call = call
    sample = camera.read()
    assert (sample["color_frame_index"], sample["depth_frame_index"]) == (703, 704)
    assert sorted(released) == [2, 3, 4]
    assert sample["scale_mm"] == 0.1 and (sample["color_stamp_us"], sample["depth_stamp_us"]) == (1003, 1004)
    assert (sample["color_device_stamp_us"], sample["depth_device_stamp_us"]) == (300, 400)
    np.testing.assert_array_equal(sample["rgb"], pixels[3])
    np.testing.assert_array_equal(sample["depth_raw"], pixels[4])
    assert not np.shares_memory(sample["depth_raw"], pixels[4])


def test_host_pairing_never_holds_rgb_for_a_future_depth_frame():
    camera = ColorCamera.__new__(ColorCamera)
    camera.latest_depth = None
    assert camera._host_pair(dict(color_stamp_us=93), None) is None
    assert camera._host_pair(None, dict(depth_stamp_us=100)) is None
    assert camera._host_pair(dict(color_stamp_us=102), None) == dict(color_stamp_us=102, depth_stamp_us=100)
    assert camera._host_pair(None, dict(depth_stamp_us=130)) is None
    assert camera._host_pair(dict(color_stamp_us=158), None) == dict(color_stamp_us=158, depth_stamp_us=130)
    assert camera._host_pair(None, dict(depth_stamp_us=160)) is None
    assert camera._host_pair(dict(color_stamp_us=170), dict(depth_stamp_us=171))["depth_stamp_us"] == 171


def test_cache_keeps_the_first_fresh_pair_across_wrap_and_resets_on_reopen(tmp_path):
    """A slow reader should consume retained pairs without moving the latest snapshot seen by the policy."""
    def publish(sequence, stream="a"):
        meta = dict(stream_id=stream, sequence=sequence, received_monotonic_s=sequence,
                    depth=dict(depth_monotonic_s=sequence - 0.1),
                    depth_raw=np.full((2, 2), 100 + sequence, np.uint16))
        publish_shared(np.full((2, 2, 3), sequence, np.uint8), meta, tmp_path)

    for i in range(7):
        publish(i)
    previous = dict(stream_id="a", sequence=0)
    rgb, meta = read_shared(tmp_path, after=previous)
    assert meta["sequence"] == 3 and np.all(rgb == 3) and "depth_raw" not in meta
    rgb, meta = read_shared(tmp_path, depth=True, after=previous, since_s=3)
    assert meta["sequence"] == 4 and np.all(rgb == 4) and np.all(meta["depth_raw"] == 104)
    latest, cursor = read_shared(tmp_path)
    assert cursor["sequence"] == 6 and np.all(latest == 6)
    assert read_shared(tmp_path, after=cursor)[0] is None
    publish(0, stream="b")
    assert read_shared(tmp_path, after=cursor)[1]["stream_id"] == "b"


def test_recording_follows_each_camera_across_early_and_late_samples(tmp_path, monkeypatch):
    """Two publications between reads, then none. Keep each RGB-D pair and every intervening tick."""
    import av
    from data_collection.recorder import Recorder
    from src.utils.dataset import iter_servo
    from tests.test_data_collection import simulated_rows

    settings = load("recording")
    cameras = load("camera")["cameras"]
    for name, camera in cameras.items():
        monkeypatch.setitem(camera, "cache", str(tmp_path / name))
        monkeypatch.setitem(camera, "height", 64)
        monkeypatch.setitem(camera, "width", 64)
    schedule = iter([(0,), (1,), (2, 3), (), (), (4,), (5, 6), ()])
    count = 0

    def robot(last):
        nonlocal count
        count += 1
        burst = next(schedule, ())
        if count == 8:
            done.set()
        for index, name in enumerate(settings["images"].values()):
            for number in (burst if index == 0 else [count - 1]):
                now = time.monotonic()
                meta = dict(sequence=number, stream_id=name, received_monotonic_s=now, fps=settings["fps"],
                            calibration=dict(rgb=dict(height=64, width=64, fx=64, fy=64, cx=32, cy=32)),
                            depth=dict(scale_mm=0.1, depth_monotonic_s=now),
                            depth_raw=np.full((64, 64), number, np.uint16))
                publish_shared(np.full((64, 64, 3), number * 20, np.uint8), meta, tmp_path / name)
        return simulated_rows(last)

    done = threading.Event()
    recorder = Recorder(cache_readers(), robot, tmp_path / "data")
    root = recorder.begin("Test camera clocks")
    try:
        assert done.wait(3)
    finally:
        recorder.close()
    assert recorder.last_error is None
    samples = [read_sensors(root, 0, i) for i in range(recorder.frames)]
    for view in settings["images"]:
        assert [s["cameras"][view]["sequence"] for s in samples] == list(range(1, len(samples) + 1))
    assert len(samples) == 6
    for view in settings["images"]:
        video, = (root / "videos" / f"observation.images.{view}").rglob("*.mp4")
        with av.open(str(video)) as container:
            means = [f.to_ndarray(format="rgb24").mean() for f in container.decode(video=0)]
        np.testing.assert_allclose(means, np.arange(1, 7) * 20, atol=3)
    for i in range(len(samples)):
        for raw, meta in read_depth(root, 0, i).values():
            assert meta["sequence"] == i + 1 and np.all(raw == i + 1)
    assert [row["sequence"] for row in iter_servo(root, 0)] == list(range(6))


def test_recorded_depth_pairs_keep_native_resolution_and_leave_rgb_contract_unchanged(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from data_collection import recorder as module
    from data_collection.verify import verify
    from src.camera.camera import _CameraParam
    from data_collection.recorder import Recorder
    from src.robot.model import load_calibration
    from src.robot.telemetry import ServoTelemetry, read_history

    settings = dict(load("recording"), fps=10, depth_views=["fixed", "wrist"])
    cameras = load("camera")["cameras"]
    for name, config in cameras.items():
        monkeypatch.setitem(config, "cache", str(tmp_path / name))
    telemetry = ServoTelemetry(tmp_path / "servo.ring", 200, simulation=False)
    monkeypatch.setitem(load("robot")["servo"], "telemetry_path", str(telemetry.path))
    monkeypatch.setattr(module, "CONFIG_DIR", tmp_path)
    params = _CameraParam()
    params.depthIntrinsic.fx = 480
    params.depthDistortion.k6 = 0.5
    params.rot[:] = np.eye(3).ravel()
    params.trans[:] = [15, 0, 0]
    recorded_rows = []
    tick, stale = 0, False
    recorded = threading.Event()

    def row(last):
        nonlocal tick
        tick += 1
        if tick == 5:
            recorded.set()
        for view, name in settings["images"].items():
            cfg = cameras[name]
            h, w = cfg["height"], cfg["width"]
            camera = SimpleNamespace(intrinsics=dict(fx=3, fy=4, cx=0.5, cy=1.25), distortion=[1, 2, 3, 4, 5],
                                     device_info={"serial_number": "synthetic-" + view},
                                     registered_depth=params.registered_optics()
                                     if view in settings["depth_views"] else None,
                                     color_controls=None, depth_pairing=cfg["depth_pairing"])
            stamp = round(time.monotonic() * 1e6)
            frame = dict(rgb=np.full((h, w, 3), tick, np.uint8), frame_index=tick,
                         color_frame_index=100 + tick, depth_frame_index=200 + tick,
                         color_stamp_us=stamp, color_device_stamp_us=tick * 100)
            if view in settings["depth_views"]:
                raw = np.full((h, w), 1000 + tick, np.uint16)
                raw[0, :3] = [0, 1, 65535]
                frame.update(depth_raw=raw, scale_mm=0.1, depth_device_stamp_us=tick * 100 - 5,
                             depth_stamp_us=stamp - (1_000_000 if stale else 200))
            bgr, metadata = frame_payload(frame, camera, cfg, 0, "camera-stream")
            publish_shared(bgr, metadata, Path(cfg["cache"]))
        now = time.monotonic()
        telemetry(dict(t_s=now, source="teleop", hold=None, fault=None, command_rad=[0.2] * 6,
                       velocity_rad_s=[0.1] * 6, details=dict(deadman=True),
                       command_gripper_m=0.01, command_gripper_force_n=5.0, target_gripper_m=0.03,
                       target_rad=[0.25] * 6, measured_rad=[0.1] * 6, measured_gripper_m=0.02,
                       measured_velocity_rad_s=[0.05] * 6, measured_effort_nm=[tick / 10] * 6,
                       measured_gripper_force_n=0.4, gripper_enabled=True, feedback_stamp_s=now - 0.002,
                       tracking_error_rad=0.1))
        rows = read_history(last)
        recorded_rows.extend(rows)
        return rows

    recorder = Recorder(cache_readers(), row, tmp_path / "data", settings)
    assert recorder.status()["depth_views"] == ["fixed", "wrist"]
    # Applying a new calibration after constructing the recorder must affect this episode.
    snapshot = {name: dict(mount=cfg["mount"], calibration=None) for name, cfg in cameras.items()}
    transform = np.eye(4)
    transform[:3, 3] = [0.01, 0.02, 0.03]
    extrinsics = dict(parent_frame="link6", T_reference_camera=transform.tolist())
    snapshot["dabai"]["calibration"] = dict(extrinsics=extrinsics)
    (tmp_path / "camera.yaml").write_text(json.dumps(dict(cameras=snapshot)))
    root = recorder.begin("Record registered depth")
    assert recorded.wait(5)
    recorder.finish()
    recorder.thread.join()
    assert recorder.status()["error"] is None
    assert root.name == settings["datasets"]["real"]
    snapshot["dabai"]["calibration"] = None
    (tmp_path / "camera.yaml").write_text(json.dumps(dict(cameras=snapshot)))
    info = json.loads((root / "meta/info.json").read_text())
    assert not any("depth" in key for key in info["features"])
    assert info["total_frames"] == recorder.frames >= 4
    assert depth_views(root, 0) == ["fixed", "wrist"] and depth_views(root, 1) == []
    assert set(read_depth(root, 0, 0, view="wrist")) == {"wrist"}
    assert depth_path(root, 0).stat().st_size < 2 * 1280 * 800 * recorder.frames
    for index in reversed(range(recorder.frames)):
        sensors = read_sensors(root, 0, index)
        assert sensors["frame_index"] == index and sensors["arm"] == recorded_rows[index + 1]
        assert sensors["pose_calibration"] == load_calibration()
        fixed, wrist = sensors["cameras"]["fixed"], sensors["cameras"]["wrist"]
        assert fixed["device_info"]["serial_number"] == "synthetic-fixed"
        assert fixed["calibration"] is None and fixed["T_reference_upright"] is None
        assert fixed["recorded_intrinsics"] == dict(width=640, height=400, fx=1.5, fy=2, cx=0, cy=0.375)
        registered = wrist["registered_depth"]
        assert registered["intrinsics"]["fx"] == 480 and registered["distortion"]["k6"] == 0.5
        assert registered["rotation_depth_to_rgb"] == np.eye(3).ravel().tolist()
        assert registered["translation_depth_to_rgb_mm"] == [15, 0, 0]
        assert wrist["native_intrinsics"]["cx"] == 0.5 and wrist["recorded_intrinsics"]["cx"] == 638.5
        assert wrist["native_distortion"] == [1, 2, 3, 4, 5] and wrist["distortion"] == [1, 2, -3, -4, 5]
        assert wrist["calibration"]["extrinsics"]["parent_frame"] == "link6"
        np.testing.assert_array_equal(wrist["T_reference_upright"], transform @ np.diag([-1, -1, 1, 1]))
        assert sensors["cameras"]["alternate"]["sequence"] == index + 2
        frames = read_depth(root, 0, index)
        assert set(frames) == {"fixed", "wrist"}
        for view, (raw, meta) in frames.items():
            expected = np.full((480, 640) if view == "wrist" else (800, 1280), 1002 + index, np.uint16)
            expected[0, :3] = [0, 1, 65535]
            np.testing.assert_array_equal(raw, expected[::-1, ::-1] if view == "wrist" else expected)
            assert raw.dtype == np.uint16 and meta["scale_mm"] == 0.1 and meta["sequence"] == index + 2
            assert meta["color_stamp_us"] - meta["depth_stamp_us"] == 200
            assert meta["color_device_stamp_us"] - meta["depth_device_stamp_us"] == 5
            assert meta["color_frame_index"] == sensors["cameras"][view]["color_frame_index"] == 102 + index
            assert meta["depth_frame_index"] == sensors["cameras"][view]["depth_frame_index"] == 202 + index
            assert meta["depth_stamp_us"] == sensors["cameras"][view]["depth_stamp_us"]
            assert meta["pairing"] == ("host" if view == "wrist" else "device")

    stale = True
    with pytest.raises(StaleObservation, match="fixed view is stale"):
        recorder.begin("Stale depth")
    recorder.close()
    assert not depth_path(root, 1).exists() and not sensor_path(root, 1).exists()
    assert "depth_raw" not in read_shared(tmp_path / settings["images"]["wrist"])[1]
    policy = CameraViews(cache_readers(), settings)([0.1] * 6, 0.02, time.monotonic())
    assert "depth" not in policy
    assert policy["observation.images.fixed"].shape == (400, 640, 3)

    settings["depth_views"] = []
    rgb_only = Recorder(cache_readers(), row, tmp_path / "data", settings)
    assert rgb_only.begin("Record RGB with telemetry") == root
    rgb_only.close()
    assert rgb_only.status()["error"] is None and not depth_views(root, 1)
    latest = read_sensors(root, 1, 0)
    assert latest["arm"]["command"]["target_gripper_opening_m"] == 0.03
    assert latest["cameras"]["wrist"]["calibration"] is None and "depth_stamp_us" not in latest["cameras"]["wrist"]
    assert read_sensors(root, 0, 0)["cameras"]["wrist"]["calibration"] is not None

    first, second = verify(root)
    assert first["frames"] == first["ticks"] == recorder.frames
    assert first["peak_depth_ms"] == pytest.approx(dict(fixed=0.005, wrist=0.2), abs=1e-6)
    assert all(sum(counts.values()) == 0 for counts in first["streams"].values())
    assert first["streams"] == recorder.status()["quality"]["streams"]
    assert not second["peak_depth_ms"] and "wrist/depth" not in second["streams"]
    assert rgb_only.status()["quality"]["pending"] == 0

    for path in (sensor_path(root, 0), depth_path(root, 0), next((root / "videos").rglob("*.mp4"))):
        hidden = path.rename(tmp_path / "hidden")
        with pytest.raises(FileNotFoundError):
            verify(root)
        hidden.rename(path)

    parquet = sorted((root / "data").rglob("*.parquet"))[0]
    table = pq.read_table(parquet)
    rows = table.to_pylist()
    rows[1]["action"][0] += 0.01
    pq.write_table(table.from_pylist(rows, schema=table.schema), parquet)
    with pytest.raises(ValueError, match="episode 0, frame 1: action"):
        verify(root)
    pq.write_table(table, parquet)
    extra = root / "depth/episode-000002.tmp"
    extra.touch()
    with pytest.raises(ValueError, match="Unreferenced"):
        verify(root)


def test_source_indices_distinguish_camera_and_publication_gaps_and_host_depth_reuse():
    from data_collection.quality import CaptureQuality

    quality = CaptureQuality()
    for i, (stream, sequence, color, depth) in enumerate([("a", 0, 11, 3), ("a", 1, 13, 3), ("b", 0, 50, 51)]):
        view = dict(stream_id=stream, sequence=sequence, color_frame_index=color, depth_frame_index=depth,
                    color_monotonic_s=i, depth_monotonic_s=i - 0.01)
        quality.add(dict(sample_monotonic_s=i, cameras=dict(wrist=view, fixed=dict(color_monotonic_s=i + 0.03))))
    result = quality.summary()
    assert result["fps"] == 1 and result["peak_spread_ms"] == pytest.approx(30)
    assert result["streams"] == {
        "fixed/worker": dict(skipped=0, repeated=0, resets=0, missing=3),
        "fixed/rgb": dict(skipped=0, repeated=0, resets=0, missing=3),
        "wrist/worker": dict(skipped=0, repeated=0, resets=1, missing=0),
        "wrist/rgb": dict(skipped=1, repeated=0, resets=1, missing=0),
        "wrist/depth": dict(skipped=0, repeated=1, resets=1, missing=0),
    }


def test_depth_predictor_preserves_every_code_and_reads_existing_planes(tmp_path):
    import pyarrow as pa

    from data_collection.recorder import depth_writer

    raw = np.random.default_rng(3).permutation(65536).astype(np.uint16).reshape(256, 256)
    original = raw.copy()
    metadata = dict(intrinsics=dict(height=256, width=256), scale_mm=0.1)
    with depth_writer(depth_path(tmp_path, 0), {"fixed": raw.shape}) as write:
        write({"fixed": (raw, metadata)})
    np.testing.assert_array_equal(original, raw)

    schema = pa.schema({"metadata": pa.string(), "fixed": pa.binary(raw.nbytes)},
                       metadata={"layout": "uint16, low then high byte planes"})
    planes = raw.view(np.uint8).reshape(-1, 2).T.tobytes()
    with pa.ipc.new_file(str(depth_path(tmp_path, 1)), schema) as writer:
        writer.write_batch(pa.record_batch([[json.dumps({"fixed": metadata})], [planes]], schema=schema))
    for episode in (0, 1):
        decoded, info = read_depth(tmp_path, episode, 0, view="fixed")["fixed"]
        np.testing.assert_array_equal(decoded, original)
        assert info == metadata
