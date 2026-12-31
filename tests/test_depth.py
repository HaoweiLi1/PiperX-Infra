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
from src.utils.dataset import depth_path, depth_views, read_depth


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
        return {"ob_pipeline_wait_for_frameset": 2, "ob_frameset_color_frame": 3, "ob_frameset_depth_frame": 4,
                "ob_depth_frame_get_value_scale": 0.1, "ob_frame_time_stamp_us": args[0] * 100,
                "ob_frame_system_time_stamp_us": 1000 + args[0]}[name]

    camera._call = call
    sample = camera.read()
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


def test_recorded_depth_pairs_keep_native_resolution_and_leave_rgb_contract_unchanged(tmp_path, monkeypatch):
    from data_collection.recorder import Recorder

    settings = dict(load("recording"), fps=10, depth_views=["fixed", "wrist"])
    cameras = load("camera")["cameras"]
    for name, config in cameras.items():
        monkeypatch.setitem(config, "cache", str(tmp_path / name))
    tick, stale = 0, False
    recorded = threading.Event()

    def row():
        nonlocal tick
        tick += 1
        if tick == 5:
            recorded.set()
        for view, name in settings["images"].items():
            cfg = cameras[name]
            h, w = cfg["height"], cfg["width"]
            camera = SimpleNamespace(intrinsics=dict(fx=3, fy=4, cx=0.5, cy=1.25), distortion=[1, 2, 3, 4, 5],
                                     color_controls=None, depth_pairing=cfg["depth_pairing"])
            stamp = round(time.monotonic() * 1e6)
            frame = dict(rgb=np.full((h, w, 3), tick, np.uint8), frame_index=tick,
                         color_stamp_us=stamp, color_device_stamp_us=tick * 100)
            if view in settings["depth_views"]:
                raw = np.full((h, w), 1000 + tick, np.uint16)
                raw[0, :3] = [0, 1, 65535]
                frame.update(depth_raw=raw, scale_mm=0.1, depth_device_stamp_us=tick * 100 - 5,
                             depth_stamp_us=stamp - (1_000_000 if stale else 200))
            bgr, metadata = frame_payload(frame, camera, cfg, 0, "camera-stream")
            publish_shared(bgr, metadata, Path(cfg["cache"]))
        return dict(fresh=True, simulation=True, received_monotonic_s=time.monotonic(),
                    joint_positions_rad=[0.1] * 6, gripper_opening_m=0.02,
                    command=dict(stream_id="arm", joint_positions_rad=[0.2] * 6, gripper_opening_m=0.01))

    recorder = Recorder(cache_readers(), row, tmp_path / "data", settings)
    assert recorder.status()["depth_views"] == ["fixed", "wrist"]
    root = recorder.begin("Record registered depth")
    assert recorded.wait(5)
    recorder.finish()
    recorder.thread.join()
    assert recorder.status()["error"] is None
    info = json.loads((root / "meta/info.json").read_text())
    assert not any("depth" in key for key in info["features"])
    assert info["total_frames"] == recorder.frames >= 4
    assert depth_views(root, 0) == ["fixed", "wrist"] and depth_views(root, 1) == []
    assert set(read_depth(root, 0, 0, view="wrist")) == {"wrist"}
    assert depth_path(root, 0).stat().st_size < 2 * 1280 * 800 * recorder.frames
    for index in reversed(range(recorder.frames)):
        frames = read_depth(root, 0, index)
        assert set(frames) == {"fixed", "wrist"}
        for view, (raw, meta) in frames.items():
            expected = np.full((480, 640) if view == "wrist" else (800, 1280), 1002 + index, np.uint16)
            expected[0, :3] = [0, 1, 65535]
            np.testing.assert_array_equal(raw, expected[::-1, ::-1] if view == "wrist" else expected)
            assert raw.dtype == np.uint16 and meta["scale_mm"] == 0.1 and meta["sequence"] == index + 2
            assert meta["color_stamp_us"] - meta["depth_stamp_us"] == 200
            assert meta["color_device_stamp_us"] - meta["depth_device_stamp_us"] == 5
            assert meta["pairing"] == ("host" if view == "wrist" else "device")

    stale = True
    with pytest.raises(StaleObservation, match="fixed view is stale"):
        recorder.begin("Stale depth")
    recorder.close()
    assert not depth_path(root, 1).exists()
    assert "depth_raw" not in read_shared(tmp_path / settings["images"]["wrist"])[1]
    policy = CameraViews(cache_readers(), settings)([0.1] * 6, 0.02, time.monotonic())
    assert "depth" not in policy
    assert policy["observation.images.fixed"].shape == (400, 640, 3)
