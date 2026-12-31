"""Data-collection checks: episode recording, camera selection and recovery, without devices.

Covers data_collection and src/camera with synthetic pictures, feedback and caches in temporary directories.

    pytest tests/test_data_collection.py [-k "name words"]
"""

import copy
import functools
import gc
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from src.utils.config import load


@pytest.mark.parametrize("device_serial", [b"wrist-camera", b"other-camera"])
def test_camera_verifies_serial_missing_from_usb_list(monkeypatch, device_serial):
    """A DaBai with a blank list serial may stream only after device info confirms its identity."""
    from src.camera.camera import ColorCamera

    camera = ColorCamera.__new__(ColorCamera)
    replies = {
        "ob_create_context": 1,
        "ob_query_device_list": 2,
        "ob_device_list_device_count": 1,
        "ob_device_list_get_device_pid": 0x0657,
        "ob_device_list_get_device_serial_number": b"",
        "ob_device_list_get_device": 3,
        "ob_device_get_device_info": 4,
        "ob_device_info_serial_number": device_serial,
        "ob_create_pipeline_with_device": 5,
    }
    calls = []

    def call(name, *args):
        """Return SDK handles and record when each handle is used or released."""
        calls.append((name, args))
        return replies.get(name)

    monkeypatch.setattr(camera, "_call", call)
    if device_serial == b"wrist-camera":
        assert camera._selected_pipeline(0x0657, "wrist-camera") == 5
    else:
        with pytest.raises(ValueError, match="other-camera"):
            camera._selected_pipeline(0x0657, "wrist-camera")
        assert ("ob_create_pipeline_with_device", (3,)) not in calls
    assert ("ob_delete_device_info", (4,)) in calls
    assert ("ob_delete_device", (3,)) in calls


def test_camera_releases_the_frameset_when_extracting_color_fails():
    from src.camera.camera import ColorCamera

    camera = ColorCamera.__new__(ColorCamera)
    camera.pipeline = 1
    released = []

    def call(name, *args):
        if name == "ob_pipeline_wait_for_frameset":
            return 2
        if name == "ob_frameset_color_frame":
            raise RuntimeError("bad color frame")
        released.append((name, args))

    camera._call = call
    with pytest.raises(RuntimeError, match="bad color frame"):
        camera.read()
    assert released == [("ob_delete_frame", (2,))]


def test_upright_cache_restores_sensor_pixels_and_optics_for_calibration(tmp_path):
    from types import SimpleNamespace

    from src.camera.calibration import SharedCalibrationCapture
    from src.camera.camera import frame_payload, publish_shared, read_shared

    intrinsics = dict(width=4, height=3, fx=3, fy=4, cx=0.5, cy=1.25)
    camera = SimpleNamespace(intrinsics=intrinsics, distortion=[1, 2, 3, 4, 5], color_controls=None)
    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    frame = dict(rgb=rgb, frame_index=7, color_stamp_us=1234, color_device_stamp_us=456)
    settings = dict(rotation_deg=180, camera_id="wrist", fps=30)
    bgr, meta = frame_payload(frame, camera, settings, time.monotonic() - 0.001234, "stream")
    np.testing.assert_array_equal(bgr, rgb[::-1, ::-1, ::-1])
    assert meta["calibration"]["rgb"] == dict(intrinsics, cx=2.5, cy=0.75)
    assert meta["calibration"]["rgb_distortion"] == [1, 2, -3, -4, 5]
    publish_shared(bgr, meta, tmp_path)
    capture = SharedCalibrationCapture(lambda: read_shared(tmp_path))
    restored = capture.read()
    np.testing.assert_array_equal(restored["rgb"], rgb)
    assert restored["color_stamp_us"] == 1234 and restored["frame_index"] == 7
    assert capture.signature == ("wrist", {}, intrinsics, camera.distortion)
    publish_shared(bgr, dict(meta, device_info=dict(serial_number="other")), tmp_path)
    with pytest.raises(ValueError, match="changed"):
        capture.read()


def test_camera_worker_reopens_a_camera_that_stopped(monkeypatch):
    """A camera that stops without a published pair is invalidated once and opened again."""
    from src.camera.camera import CameraStopped
    from src.camera import camera_worker

    calls, invalidated = [], []
    monkeypatch.setattr(camera_worker, "invalidate", lambda settings, reason: invalidated.append(reason))
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda _: False)

    def run_camera(settings, event):
        calls.append(settings["camera_id"])
        if len(calls) == 1:
            raise CameraStopped("no picture", 0)

    camera_worker.capture(dict(camera_id="dabai", cache="/dev/shm/unused"), stop, run_camera)
    assert calls == ["dabai", "dabai"] and len(invalidated) == 1


def servo_row(stamp: float | None = None) -> dict:
    """Provide one servo tick with distinct measured and commanded positions, as the servo records it."""
    stamp = time.monotonic() - 0.01 if stamp is None else stamp
    return dict(t_s=stamp, source="teleop", hold=None, command_rad=[0.2] * 6, command_gripper_m=0.01,
                velocity_rad_s=[0.1] * 6, details=None,
                command_gripper_force_n=5.0, target_gripper_m=0.03, fault=None,
                target_rad=[0.25] * 6, measured_rad=[0.1] * 6,
                measured_gripper_m=0.02, measured_velocity_rad_s=[0.0] * 6, measured_effort_nm=[0.3] * 6,
                measured_gripper_force_n=0.4, gripper_enabled=True, feedback_stamp_s=stamp,
                tracking_error_rad=0.1)


def teleop_snapshot() -> dict:
    """Provide one fresh recorder state of the servo source, published and read back through its file."""
    import tempfile

    from src.robot.telemetry import read_servo_rows
    from src.robot.telemetry import ServoTelemetry

    with tempfile.TemporaryDirectory() as directory:
        telemetry = ServoTelemetry(Path(directory) / "servo.ring", 50, simulation=False)
        telemetry(dict(servo_row(), details=dict(deadman=False, gripper_hold=True)))
        return read_servo_rows(telemetry.path, 0.5, None)[-1]


@pytest.mark.parametrize("fault", [None, "stale", "foreign", "truncated"])
def test_servo_source_returns_each_row_once_and_refuses_a_stale_or_foreign_file(tmp_path, monkeypatch, fault):
    """A history reader sees each published row once; a stale file or one of another kind is refused."""
    from src.robot.telemetry import read_servo_rows
    from src.robot.telemetry import ServoTelemetry

    telemetry = ServoTelemetry(tmp_path / "servo.ring", 50, simulation=False)
    stamp = time.monotonic() - 0.05
    for sequence in range(3):
        telemetry(servo_row(stamp + sequence * 0.02))
    if fault == "stale":
        monkeypatch.setattr(time, "monotonic", lambda: stamp + 2)
    elif fault:
        bad = tmp_path / "invalid"
        data = telemetry.path.read_bytes()
        bad.write_bytes(data[:-1] if fault == "truncated" else b"[]" + data[2:])
        bad.replace(telemetry.path)
    states = read_servo_rows(telemetry.path, 0.5, None)
    if fault is None:
        assert [state["sequence"] for state in states] == [0, 1, 2] and all(state["fresh"] for state in states)
        assert states[0]["received_monotonic_s"] == pytest.approx(stamp)
        assert states[0]["joint_positions_rad"] == [0.1] * 6 and states[0]["gripper_force_n"] == 0.4
        assert states[0]["command"]["source"] == "teleop" and states[0]["simulation"] is False
        assert states[0]["command"]["joint_positions_rad"] == [0.2] * 6
        assert states[0]["command"]["joint_velocities_rad_s"] == [0.1] * 6
        assert states[0]["command"]["target_gripper_opening_m"] == 0.03 and states[0]["fault"] is None
        last = (states[-1]["command"]["stream_id"], states[-1]["sequence"])
        assert read_servo_rows(telemetry.path, 0.5, last) == []
        telemetry(servo_row(stamp + 0.06))
        assert [state["sequence"] for state in read_servo_rows(telemetry.path, 0.5, last)] == [3]
    else:
        assert len(states) == 1 and states[0]["error"] and not states[0]["available"]


def test_recent_hold_on_old_encoders_is_history_but_not_live_feedback(tmp_path, monkeypatch):
    from src.robot.telemetry import ServoTelemetry, read_history, read_state

    writer = ServoTelemetry(tmp_path / "servo.ring", 200, simulation=False)
    monkeypatch.setitem(load("robot")["servo"], "telemetry_path", str(writer.path))
    writer(dict(servo_row(), hold="stale feedback", feedback_stamp_s=time.monotonic() - 1))
    live = read_state()
    assert not live["fresh"] and not live["gripper_fresh"]
    assert read_history()[0]["command"]["hold"] == "stale feedback"


def test_servo_ring_wrap_growth_and_producer_restart(tmp_path):
    """Retain one second across wrap and variable controller details. A new producer resets the cursor."""
    from src.robot.telemetry import ServoTelemetry, read_servo_rows

    path = tmp_path / "servo.ring"
    producer = ServoTelemetry(path, 3, simulation=True)
    for sequence in range(8):
        producer(dict(servo_row(), details={"tag": sequence}))
    cursor = (producer.stream_id, 1)
    assert [row["sequence"] for row in read_servo_rows(path, 0.5, cursor)] == [5, 6, 7]
    large = "x" * 65536
    producer(dict(servo_row(), details={"tag": large}))
    rows = read_servo_rows(path, 0.5, (producer.stream_id, 5))
    assert [row["command"]["tag"] for row in rows] == [6, 7, large]
    assert [row["sequence"] for row in read_servo_rows(path, 0.5, cursor, latest=True)] == [8]
    restarted = ServoTelemetry(path, 3, simulation=False)
    restarted(servo_row())
    row, = read_servo_rows(path, 0.5, (producer.stream_id, 8))
    assert row["sequence"] == 0 and row["command"]["stream_id"] == restarted.stream_id and not row["simulation"]


def test_calibration_pairs_delayed_image_with_stationary_feedback(monkeypatch):
    """A delayed camera frame uses measured feedback from its own time, not the latest joints."""
    from types import SimpleNamespace
    from src.camera import calibration as module

    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "time", lambda: clock[0] + 1000)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(module, "observe_board", lambda *args: {"reason": None, "corners": np.zeros((6, 2)), "ids": np.arange(6)})
    reader = SimpleNamespace(read=lambda: {"stamp": clock[0], "joints": [0.0] * 6})
    capture = SimpleNamespace(latest=lambda index: {"frame_index": int(clock[0] * 1000),
        "rgb": None, "color_stamp_us": (clock[0] + 1000 - .18) * 1e6})
    frame, _, robot = module.capture_board(capture, None, reader)
    assert abs(robot["stamp"] - (frame["color_stamp_us"] / 1e6 - 1000)) < .03
    assert clock[0] - robot["stamp"] > .1


def test_calibration_apply_keeps_other_camera_yaml_anchors(tmp_path):
    """Saving shared calibration matrices must not collide with another camera's YAML anchors."""
    import yaml
    from src.camera.calibration import CalibrationSession

    config = tmp_path / 'camera.yaml'
    config.write_text('cameras:\n  fixed:\n    calibration: {a: &id001 [1, 2], b: *id001}\n'
                      '  dabai:\n    calibration: null\n')
    session = CalibrationSession(None, tmp_path)
    session.config_path, session.camera_id, session.output = config, 'dabai', tmp_path
    matrix = [[1.0, 0.0], [0.0, 1.0]]
    session.profile = {'extrinsics': {'matrix': matrix}, 'matrix': matrix}
    session.result = {'validation_passed': False}
    session.apply()
    saved = yaml.safe_load(config.read_text())
    assert saved['cameras']['fixed']['calibration'] == {'a': [1, 2], 'b': [1, 2]}
    assert saved['cameras']['dabai']['calibration'] == session.profile
    assert session.applied and not session.active


def test_collection_drives_the_simulated_arm_from_a_headset_stream_and_records_an_episode(tmp_path, monkeypatch):
    """Controller packets over the page's socket move the simulated arm; the left grip starts and saves an episode."""
    import socket
    import ssl
    from types import SimpleNamespace

    from websockets.sync.client import connect

    from scripts.data_collection import collect
    from src.robot.telemetry import read_servo_rows
    from src.robot.control import ArmLink, ControlSpec
    from src.robot.ik import Chain
    from src.robot.arm import MockArm
    from src.teleop.quest import QuestTeleop
    from src.teleop.quest import QuestPolicy
    from src.teleop.vr_server import VRServer

    recorder_calls = []
    marker = ("start", "red lego handover", "session01")
    recorder = SimpleNamespace(
        status=lambda: dict(recording=dict(state="recording" if recorder_calls[-1:] == [marker] else "idle",
                                           error=None)),
        start=lambda label, dataset: recorder_calls.append(("start", label, dataset)) or dict(
            ok=True, recording=dict(state="recording", error=None)),
        stop=lambda: recorder_calls.append("stop") or dict(ok=True, recording=dict(state="finalizing", error=None)))
    monkeypatch.setattr(collect, "recorder_client", recorder)
    settings = copy.deepcopy(load("teleop"))
    settings["ik"]["time_budget_s"] = 5.0  # The wall-clock solver budget must not decide this check on a busy host.
    chain = Chain.station()
    home = np.deg2rad(np.asarray(settings["home"]["joints_deg"], float))
    telemetry = tmp_path / "servo.ring"
    link = ArmLink(ControlSpec(functools.partial(MockArm, home, settings["gripper"]["open_m"], lag_s=0.02),
                               "teleop", telemetry, simulation=False))
    link.start()
    period = 1 / settings["rate_hz"]
    teleop = QuestTeleop(settings, chain, period, link.max_speed, link.max_acceleration)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    vr = VRServer("127.0.0.1", port, tmp_path / "tls")
    policy = QuestPolicy(teleop, vr)
    session = collect.QuestCollection(link, policy, "red lego handover", simulation=True, dataset="session01")
    policy.timeout_s = 30.0  # Scheduling stalls of a busy host must not count as a silent headset here.
    vr.start()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    start = chain.fk(home)[:3, 3]

    def packet(right_position, *, squeeze=False, left_buttons=None):
        """Return one page message with both controllers tracked and the headset looking along WebXR -Z."""
        unit = dict(x=0, y=0, z=0, w=1)
        hand = lambda position, buttons: dict(tracked=True, position=dict(zip("xyz", position)),  # noqa: E731
                                              quaternion=unit, trigger=0.0, buttons=buttons)
        return json.dumps(dict(type="controllers", head_quaternion=unit,
                               left=hand((-0.2, 1.1, -0.3), left_buttons or {}),
                               right=hand(right_position, dict(squeeze=squeeze))))

    def run(client, message, ticks):
        """Send the same controller packet before each of the given control ticks."""
        for _ in range(ticks):
            count = vr.packet_count
            client.send(message)
            deadline = time.monotonic() + 1.0
            while vr.packet_count == count and time.monotonic() < deadline:
                time.sleep(0.001)
            link.act(policy.act(link.row, time.monotonic()))
            time.sleep(period)

    try:
        with connect(f"wss://127.0.0.1:{port}", ssl=context) as client:
            run(client, packet((0.2, 1.1, -0.3)), 2)
            run(client, packet((0.2, 1.1, -0.3), left_buttons=dict(x=True)), 1)  # Align.
            run(client, packet((0.2, 1.1, -0.3)), 2)
            assert teleop.frame_calibrated and not teleop.needs_release
            for tick in range(60):  # Hold the grip and push the hand 5 cm forward (WebXR -Z).
                run(client, packet((0.2, 1.1, -0.3 - min(0.05, 0.002 * tick)), squeeze=True), 1)
            run(client, packet((0.2, 1.1, -0.35), squeeze=True), 40)
            moved = chain.fk(np.asarray(link.row["measured_rad"]))[:3, 3] - start
            np.testing.assert_allclose(moved, [0.05 * settings["mapping"]["scale"], 0, 0], atol=4e-3)
            run(client, packet((0.2, 1.1, -0.35), left_buttons=dict(squeeze=True)), 1)  # Task start.
            run(client, packet((0.2, 1.1, -0.35)), 1)
            run(client, packet((0.2, 1.1, -0.35), left_buttons=dict(squeeze=True)), 1)  # Task end.
            while not policy.events.empty():
                session.handle(policy.events.get_nowait())
            session.refresh_recorder()
            vr.publish(session.status())
            status = json.loads(client.recv(timeout=2.0))
            while status.get("type") != "status":
                status = json.loads(client.recv(timeout=2.0))
        assert recorder_calls == [marker, "stop"]
        assert status["recording"] == "idle" and status["task_open"] is False and status["simulation"] is True
        assert status["frame_calibrated"] and status["ik_ok"]
        rows = read_servo_rows(telemetry, 5.0, None)
        assert rows and all(row["command"]["source"] == "teleop" for row in rows)
        assert any(row["command"]["deadman"] for row in rows) and rows[-1]["command"]["hold"] is None
        # A silent headset holds the arm: the next tick after the timeout sends no new joint target.
        policy.timeout_s = settings["headset"]["timeout_s"]
        time.sleep(policy.timeout_s + 0.05)
        link.act(policy.act(link.row, time.monotonic()))
        assert policy.step is not None and policy.step.joints_rad is None and not policy.step.tracking
        # A program that stops deciding holds the arm: its last target expires in the control process.
        time.sleep(policy.timeout_s + 0.1)
        assert link.row["hold"] == "expired target" and not np.any(link.row["velocity_rad_s"])
    finally:
        link.close()
        vr.stop()


def test_collection_follows_a_policy_through_a_failing_decision_and_reports_it():
    """Any object with a period and an act is a policy; an explicit action rejection sends nothing, is reported, and
    the control thread keeps deciding until asked to leave."""
    from types import SimpleNamespace

    from scripts.data_collection import collect
    from src.robot.arm import ActionRejected, waypoint
    from src.robot.control import follow

    sent: list = []

    class NewPolicy:
        period_s = 0.005
        decisions = 0

        def act(self, state, now_s):
            self.decisions += 1
            if self.decisions == 3:
                raise ActionRejected("Target must be six finite joints inside the model limits")
            if self.decisions >= 8:
                session.leave.set()
            return None if self.decisions == 4 else waypoint(None, state["opening"], "teleop", now_s, 0.1)

    policy = NewPolicy()
    arm = SimpleNamespace(row=dict(opening=0.04), act=sent.append, require_running=lambda: None)
    session = collect.Collection(arm, policy, "cup")
    follow(arm, policy, session.leave, session.report)
    assert policy.decisions == 8 and len(sent) == 6 and "Control decision failed: ActionRejected" in session.message
    session.leave.clear()
    policy.decisions = 0
    with pytest.raises(ValueError):
        follow(arm, policy, session.leave)  # Without a report the error ends the loop.


def test_dual_can_preserves_two_arms_and_refuses_stale_feedback(monkeypatch):
    """Decode live-shaped CAN feedback with independent arm identities and timestamps."""
    import math
    import select
    import struct
    from src.robot.dual_feedback import DualFeedback, GRIPPER_ID, JOINT_IDS, MOTOR_IDS

    source = DualFeedback.__new__(DualFeedback)
    source.socket, source.max_age_s = object(), 0.5
    stamp = time.time()
    source.frames = {}
    for interface, offset in (("can0", 0), ("can1", 1000)):
        frames = {key: (stamp, struct.pack(">ii", 1000 + offset + i * 2, 2000 + offset + i * 2))
                  for i, key in enumerate(JOINT_IDS)}
        frames.update({key: (stamp, struct.pack(">hhi", 10 + i, 100 + i, 0))
                       for i, key in enumerate(MOTOR_IDS)})
        frames[GRIPPER_ID] = (stamp, struct.pack(">ihBB", 40000, 250, 0x40, 0))
        source.frames[interface] = frames
    monkeypatch.setattr(select, "select", lambda *_: ([], [], []))
    result = source.read()
    assert result["fresh"] and result["interface"] == "can0" and result["leader"]["interface"] == "can1"
    assert result["joint_positions_rad"][0] == pytest.approx(math.radians(1))
    assert result["leader"]["joint_positions_rad"][0] == pytest.approx(math.radians(2))
    assert result["joint_velocities_rad_s"][0] == pytest.approx(.01)
    assert result["gripper_opening_m"] == pytest.approx(.04)
    source.frames["can1"][JOINT_IDS[0]] = (stamp - 2, bytes(8))
    assert not source.read()["fresh"]
    assert len(result["leader"]["joint_efforts_nm"]) == 6
    assert not source.read_leader()["fresh"]
    # The leader alone needs no follower; its all-zero gripper frame means no gripper, not closed jaws.
    source.frames["can1"][JOINT_IDS[0]] = (stamp, struct.pack(">ii", 2000, 3000))
    source.frames["can0"].clear()
    assert source.read_leader()["fresh"] and source.read_leader()["gripper_opening_m"] == pytest.approx(.04)
    source.frames["can1"][GRIPPER_ID] = (stamp, bytes(8))
    assert source.read_leader()["fresh"] and "gripper_opening_m" not in source.read_leader()


def test_leader_session_aligns_follows_and_holds_when_the_leader_is_lost(monkeypatch):
    """Nothing moves before Enter; the arm then aligns by a planned motion and follows the leader with the
    encoder offset inside the common limits; a stop or a lost leader holds it until Enter aligns it again."""
    from types import SimpleNamespace

    from scripts.data_collection import collect
    from src.robot.control import follow
    from src.robot.arm import MockArm
    from src.robot.control import ControlSpec
    from src.robot.ik import Chain
    from src.robot.motion import ArmMotion
    from src.robot.planner import Planner
    from src.teleop.leader import LeaderArm

    marks: list = []
    monkeypatch.setattr(collect, "recorder_client", SimpleNamespace(
        status=lambda: dict(recording=dict(state="recording" if marks[-1:] == [("start", "cup", None)] else "idle",
                                           error=None)),
        start=lambda label, dataset: marks.append(("start", label, dataset)) or dict(
            ok=True, recording=dict(state="recording")),
        stop=lambda: marks.append("stop") or dict(ok=True, recording=dict(state="finalizing"))))
    settings = load("teleop")
    home = np.deg2rad(settings["home"]["joints_deg"])
    # Not `open_arm`: it publishes the simulated arm's rows to the station's servo file, which a recorder reads.
    arm = ArmMotion(ControlSpec(functools.partial(MockArm, home - np.deg2rad([20.0, 0, 0, 0, 0, 0]), 0.05), "teleop",
                                None, True), Planner(Chain.station()))
    arm.start()
    leader_state = dict(fresh=True, gripper_opening_m=0.08, joint_velocities_rad_s=[0.0] * 6)
    leader = LeaderArm(lambda: dict(leader_state), arm.joint_limits, arm.gripper_max_m)
    leader_state["joint_positions_rad"] = home - leader.offset_rad
    session = collect.LeaderCollection(arm, leader, "cup")
    control = threading.Thread(target=follow, args=(arm, session, session.leave, session.report))
    rows: list = []

    def until(condition, timeout_s=10.0):
        """Wait for the condition while keeping the arm's rows."""
        deadline = time.monotonic() + timeout_s
        while not condition():
            assert time.monotonic() < deadline, (session.phase, session.message)
            if not rows or rows[-1]["t_s"] != arm.row["t_s"]:
                rows.append(arm.row)
            time.sleep(0.001)

    recorder = threading.Thread(target=session.recorder_loop)
    recorder.start()
    control.start()
    try:
        time.sleep(0.2)
        np.testing.assert_allclose(arm.row["command_rad"], home - np.deg2rad([20.0, 0, 0, 0, 0, 0]))
        session.enter()
        until(lambda: session.phase == "following")
        speeds = np.abs([row["velocity_rad_s"] for row in rows]).max()
        profile = load("robot")["motion"]["profiles"]["free"]["joint"][0]
        assert 0 < speeds <= arm.max_speed * profile * 1.01  # Aligned at the planned pace.
        until(lambda: abs(arm.row["command_gripper_m"] - 0.08) < 1e-6)
        rows.clear()
        leader_state["joint_positions_rad"] = home - leader.offset_rad + np.deg2rad([40.0, 0, 0, 0, 0, 0])
        goal = home + np.deg2rad([40.0, 0, 0, 0, 0, 0])
        until(lambda: np.abs(np.asarray(arm.row["measured_rad"]) - goal).max() < np.deg2rad(0.5))
        speeds = np.abs([row["velocity_rad_s"] for row in rows]).max()
        assert arm.max_speed * profile * 2 < speeds <= arm.max_speed * 1.001
        assert arm.row["fault"] is None and arm.row["source"] == "teleop"
        session.enter()
        session.enter()
        until(lambda: len(marks) == 2)
        assert marks == [("start", "cup", None), "stop"]
        session.enter()
        until(lambda: len(marks) == 3)
        marks.append("stop by the station page")  # The recorder is idle again without this program's marker.
        session.enter()
        until(lambda: len(marks) == 5)
        assert marks[-1] == ("start", "cup", None)  # The marker follows the recorder's state, not a copy of it.
        session.enter()
        # The operator's stop: the arm holds while the leader moves on, and Enter aligns it again.
        session.stopping.set()
        until(lambda: session.phase == "waiting" and not np.any(arm.row["velocity_rad_s"]))
        held = arm.row["command_rad"]
        leader_state["joint_positions_rad"] = home - leader.offset_rad
        time.sleep(0.2)
        assert arm.row["command_rad"] == held and arm.row["fault"] is None
        session.enter()
        until(lambda: session.phase == "following")
        del leader_state["gripper_opening_m"]  # A leader without a gripper leaves the jaws where they are.
        leader_state.update(fresh=False, error="can1: missing")
        until(lambda: session.phase == "waiting" and not np.any(arm.row["velocity_rad_s"]))
        assert "can1: missing" in session.message
        held = arm.row["command_rad"]
        leader_state.update(fresh=True, joint_positions_rad=home - leader.offset_rad)
        time.sleep(0.2)
        assert arm.row["command_rad"] == held and arm.row["command_gripper_m"] == pytest.approx(0.08)
        session.enter()
        until(lambda: session.phase == "following")
        np.testing.assert_allclose(arm.row["measured_rad"], home, atol=np.deg2rad(2.5))
        assert arm.row["command_gripper_m"] == pytest.approx(0.08)
    finally:
        session.leave.set()
        control.join()
        recorder.join()
        arm.close()



def recorded_views(now_s=time.monotonic):
    """Provide readers of three synthetic views at the configured camera resolutions, each a constant colour."""
    cameras, views = load("camera")["cameras"], load("recording")["images"]
    return {view: (lambda shade=50 * index + 50, size=(cameras[camera]["height"], cameras[camera]["width"]):
                   (np.full((*size, 3), shade, np.uint8), now_s()))
            for index, (view, camera) in enumerate(views.items())}


@pytest.fixture(params=[True, False], ids=["gc on", "gc off"])
def automatic_gc(request):
    """Set automatic garbage collection as a caller may have it; the recorder must leave it so."""
    before = gc.isenabled()
    (gc.enable if request.param else gc.disable)()
    yield request.param
    (gc.enable if before else gc.disable)()


def test_recorder_writes_a_lerobot_dataset_of_three_views_state_and_command(tmp_path, monkeypatch, automatic_gc):
    """Two episodes of one start and stop each become one LeRobot dataset that loads with its own reader.

    No automatic collection may run while samples are taken: one stopped the process for about 90 ms, which
    refused a start or discarded the episode. It is back as it was before the save."""
    from data_collection.recorder import Recorder
    from src.robot.telemetry import read_history
    from src.robot.telemetry import ServoTelemetry
    from lerobot.datasets import LeRobotDataset

    telemetry = ServoTelemetry(tmp_path / "servo.ring", 200, simulation=True)
    monkeypatch.setitem(load("robot")["servo"], "telemetry_path", str(telemetry.path))
    rows = 0
    sampling, saving = [], []  # Whether automatic collection was on at each sample and at each save.
    save_episode = LeRobotDataset.save_episode
    monkeypatch.setattr(LeRobotDataset, "save_episode",
                        lambda dataset: saving.append(gc.isenabled()) or save_episode(dataset))

    def read_robot(last):
        """Publish a new servo row, whose command grows with every tick, and read it back."""
        nonlocal rows
        sampling.append(gc.isenabled())
        row = servo_row()
        row["command_rad"] = [0.2 + 0.001 * rows] * 6
        rows += 1
        telemetry(row)
        return read_history(last)

    settings = dict(load("recording"), depth_views=[], fps=10)
    recorder = Recorder(recorded_views(), read_robot, tmp_path / "data", settings)
    assert recorder.status()["state"] == "idle" and not recorder.finish()
    for task in ("hand over the tissue", "wait"):
        path = recorder.begin(task)
        assert recorder.status()["state"] == "recording"
        with pytest.raises(ValueError, match="open"):
            recorder.begin("again")
        time.sleep(0.45)
        assert recorder.finish() and not recorder.finish()
        while recorder.status()["state"] == "finalizing":
            time.sleep(0.05)
    recorder.close()
    assert path == tmp_path / "data" / settings["datasets"]["simulated"] and recorder.status()["error"] is None
    assert sampling and not any(sampling) and saving == [automatic_gc] * 2 and gc.isenabled() == automatic_gc

    dataset = LeRobotDataset("simulated", root=path)
    assert dataset.meta.robot_type == "piper_x_simulated" and dataset.fps == 10 and dataset.num_episodes == 2
    assert dataset.meta.info.codebase_version == "v3.0"
    cameras = load("camera")["cameras"]
    for view, camera in settings["images"].items():
        feature = dataset.features[f"observation.images.{view}"]
        assert feature["dtype"] == "video"
        height, width = cameras[camera]["height"], cameras[camera]["width"]
        assert tuple(feature["shape"]) == ((400, 640, 3) if width == 1280 else (height, width, 3))
    assert 8 <= dataset.num_frames <= 12
    first, last = dataset[0], dataset[dataset.num_frames - 1]
    assert first["task"] == "hand over the tissue" and last["task"] == "wait"
    assert first["episode_index"] == 0 and last["episode_index"] == 1
    np.testing.assert_allclose(first["observation.state"], [0.1] * 6 + [0.02], atol=1e-6)
    np.testing.assert_allclose(first["action"][6], 0.01, atol=1e-6)
    assert last["action"][0] > first["action"][0] >= 0.2  # The command of each frame's own tick.
    np.testing.assert_allclose(first["action"][0], 0.201, atol=1e-6)  # Sampled after the dataset was opened.
    # Each view keeps its own picture (constant shades 50, 100, 150 of 255) through the video codec.
    for index, view in enumerate(settings["images"]):
        picture = first[f"observation.images.{view}"]
        assert picture.shape[0] == 3 and abs(float(picture.mean()) * 255 - (50 * index + 50)) < 4


def test_recording_keeps_sampling_while_storage_is_blocked(tmp_path, monkeypatch):
    """Hold an Arrow write across multiple camera periods, then stop with a backlog."""
    from contextlib import contextmanager
    import av
    import pyarrow.parquet as pq
    from data_collection import recorder as recording
    from src.utils.dataset import iter_servo, read_sensors

    blocked, release, sampled = threading.Event(), threading.Event(), threading.Event()
    original = recording.sensor_writer

    @contextmanager
    def slow_storage(*args):
        with original(*args) as write:
            def store(sample, rows):
                blocked.set()
                release.wait()
                write(sample, rows)

            yield store

    def robot(last):
        if blocked.is_set() and last[1] >= 6:
            sampled.set()
        return simulated_rows(last)

    monkeypatch.setattr(recording, "sensor_writer", slow_storage)
    recorder = recording.Recorder(recorded_views(), robot, tmp_path, dict(load("recording"), depth_views=[]))
    path = recorder.begin("Reach")
    try:
        assert blocked.wait(2)
        assert sampled.wait(2)
        assert recorder.finish()
        assert recorder.status()["state"] == "finalizing"
    finally:
        release.set()
        recorder.close()

    assert recorder.status()["error"] is None and recorder.episodes == 1
    count = recorder.frames
    assert count >= 6 and pq.read_table(path / "data").num_rows == count
    assert [t["sequence"] for t in iter_servo(path, 0)] == list(range(count))
    assert read_sensors(path, 0, count - 1)["arm"]["sequence"] == count - 1
    videos = list((path / "videos").rglob("*.mp4"))
    assert len(videos) == 3
    for video in videos:
        with av.open(str(video)) as container:
            assert sum(1 for _ in container.decode(video=0)) == count


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_writer_failure_ends_capture_and_reports_the_original_error(tmp_path, monkeypatch):
    """A writer can fail before the sampling thread receives Stop."""
    from contextlib import contextmanager
    from data_collection import recorder as recording

    @contextmanager
    def broken_storage(*args):
        def fail(sample, rows):
            raise OSError("disk full")

        yield fail

    monkeypatch.setattr(recording, "sensor_writer", broken_storage)
    recorder = recording.Recorder(recorded_views(), simulated_rows, tmp_path, dict(load("recording"), depth_views=[]))
    path = recorder.begin("Reach")
    try:
        recorder.thread.join(3)
        assert recorder.status()["state"] == "idle"
        assert recorder.status()["error"] == "Episode discarded: disk full"
        assert not list(path.rglob("*.parquet"))
        assert recorder.episodes == 0
    finally:
        recorder.close()


def test_verify_checks_the_command_even_between_images():
    from data_collection.verify import check_tick

    first = teleop_snapshot()
    sent = dict(first["command"], sequence=1, monotonic_s=first["command"]["monotonic_s"] + 0.005)
    tick = dict(first, sequence=1, command=sent, joint_velocities_rad_s=None, joint_efforts_nm=None)
    check_tick(tick, first, "frame 0")
    for change in (dict(sequence=0), dict(gripper_opening_m=float("nan"))):
        with pytest.raises(ValueError, match="frame 0"):
            check_tick(dict(tick, command=dict(sent, **change)), first, "frame 0")
    with pytest.raises(ValueError, match="discontinuous"):
        check_tick(dict(tick, sequence=3, command=dict(sent, sequence=3)), first, "frame 0")


def test_servo_history_deduplicates_repeated_samples(tmp_path):
    from data_collection.recorder import sensor_writer
    from src.utils.dataset import iter_servo, sensor_path

    def row(n):
        return {"sequence": n}

    with sensor_writer(sensor_path(tmp_path, 0), {}) as write:
        write({"arm": row(1)}, [])
        write({"arm": row(1)}, [row(2), row(3)])
        write({"arm": row(4)}, [row(5)])
    assert list(iter_servo(tmp_path, 0)) == [row(n) for n in range(1, 6)]


@pytest.mark.parametrize("overflow", [False, True])
def test_named_recording_preserves_each_servo_tick_through_stop(tmp_path, monkeypatch, overflow):
    """A 30 Hz recording drains 200 Hz telemetry, including final ticks after the last image."""
    from data_collection.recorder import Recorder
    from src.robot.telemetry import ServoTelemetry, read_history
    from src.utils.dataset import iter_servo, read_sensors, sensor_path
    from webpage.station import app, replay

    telemetry = ServoTelemetry(tmp_path / "servo.ring", 200, simulation=True)
    monkeypatch.setitem(load("robot")["servo"], "telemetry_path", str(telemetry.path))
    views = recorded_views()
    read_wrist = views["wrist"]

    def publish(count, lag_s=0.0):
        now = time.monotonic() - lag_s
        for i in range(count):
            tick = servo_row(now - (count - i - 1) / 200)
            tick["measured_effort_nm"][0] = telemetry.sequence / 100
            telemetry(tick)

    def read(last):
        if last is None:
            publish(1)  # Preflight, then the first recorded image.
        elif recorder.stop.is_set():
            # Sequence 23 was issued before Stop but had not been published on the first final read.
            if telemetry.sequence == 23:
                snapshot = read_history(last)
                publish(1, lag_s=time.monotonic() - recorder.stopped_s + 0.0001)
                return snapshot
            publish(1)
        elif overflow:
            publish(201)  # Overwrite the first unsaved tick of the one-second window.
        else:
            publish(6 if last[1] == 1 else 7, lag_s=0.01)
        return read_history(last)

    def wrist():
        if telemetry.sequence == 22:
            publish(1)
            recorder.finish()  # Between the last servo read and the last image.
        return read_wrist()

    recorder = Recorder(dict(views, wrist=wrist), read, tmp_path, dict(load("recording"), depth_views=[]))
    path = recorder.begin("Reach", "Sensor trial")
    recorder.thread.join(5)
    recorder.close()
    if overflow:
        assert "Missing servo tick 2" in recorder.status()["error"]
        assert not sensor_path(path, 0).exists()
        return
    assert recorder.status()["error"] is None
    ticks = list(iter_servo(path, 0))
    assert [row["sequence"] for row in ticks] == list(range(1, 24))
    assert [row["joint_efforts_nm"][0] for row in ticks] == [i / 100 for i in range(1, 24)]
    assert recorder.frames == 4
    for index, sequence in enumerate([1, 7, 14, 21]):
        sample = read_sensors(path, 0, index)
        assert sample["servo_rate_hz"] == 200 and sample["arm"] == ticks[sequence - 1]

    monkeypatch.setattr(replay, "ORIGINAL_DIR", tmp_path)
    page = app.create_app().test_client()
    url = "/episodes/Sensor%20trial/0"
    assert page.get(url).json["origin_s"] == ticks[0]["command"]["monotonic_s"]
    groups = page.get(url + "/timeline/1/4").json["groups"]
    assert [len(group) for group in groups] == [7, 7, 3]
    assert [r["sequence"] for group in groups for r in group] == list(range(7, 24))
    assert groups[-1][-1]["joint_efforts_nm"][0] == 0.23


def test_recorder_discards_an_episode_when_a_view_goes_stale_and_keeps_arm_kinds_apart(tmp_path):
    """A stale view ends the episode without saving it; a real-arm start opens the other dataset."""
    from scripts.data_collection import recorder as service
    from data_collection.recorder import Recorder

    clock = dict(lag_s=0.0)
    views = recorded_views(lambda: time.monotonic() - clock["lag_s"])
    kind = dict(simulation=True)

    def read_robot(last):
        """Return one fresh servo row of the selected arm kind."""
        return [dict(simulated_rows(last)[0], simulation=kind["simulation"])]

    settings = dict(load("recording"), depth_views=[], fps=20)
    recorder = Recorder(views, read_robot, tmp_path / "data", settings)
    with pytest.raises(ValueError, match="task"):
        service.handle(recorder, "POST", "/start", dict(label=" "))
    assert service.handle(recorder, "POST", "/start", dict(label="wave"))["recording"]["state"] == "recording"
    time.sleep(0.2)
    clock["lag_s"] = 5.0
    time.sleep(0.3)
    status = service.handle(recorder, "GET", "/status", {})["recording"]
    assert status["state"] == "idle" and "fixed view is stale" in status["error"] and status["frames"] == 0
    assert service.handle(recorder, "POST", "/stop", {})["ok"]
    with pytest.raises(ValueError, match="stale"):
        recorder.begin("wave")  # A start needs every view fresh.
    clock["lag_s"] = 0.15  # Fresh enough for a page, too old to stand beside the arm's values of this tick.
    with pytest.raises(ValueError, match="stale"):
        recorder.begin("wave")
    clock["lag_s"] = 0.0
    kind["simulation"] = False
    path = recorder.begin("wave")
    time.sleep(0.2)
    assert recorder.finish()
    recorder.close()
    assert path.name == settings["datasets"]["real"]
    from lerobot.datasets import LeRobotDataset

    assert LeRobotDataset("real", root=path).num_episodes == 1
    simulated = LeRobotDataset.resume("simulated", root=tmp_path / "data" / settings["datasets"]["simulated"])
    assert simulated.meta.total_episodes == 0  # The discarded episode left nothing behind.


def simulated_rows(last, stream="a"):
    """Return one fresh servo tick of the simulated arm from the control process `stream`."""
    now = time.monotonic()
    return [dict(fresh=True, simulation=True, received_monotonic_s=now, sequence=0 if last is None else last[1] + 1,
                 joint_positions_rad=[0.1] * 6, gripper_opening_m=0.02,
                 command=dict(stream_id=stream, monotonic_s=now, joint_positions_rad=[0.2] * 6,
                              gripper_opening_m=0.01))]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_recorder_ends_after_a_failed_save_and_a_restart_appends_without_repeating_frames(tmp_path, monkeypatch):
    """A saved episode is complete on disk at once. A save that fails after the rows were written reaches the
    status and ends the recording; the restarted recorder appends, and no frame index is repeated."""
    from data_collection.recorder import Recorder
    from lerobot.datasets import LeRobotDataset

    def episode(recorder):
        path = recorder.begin("wave")
        time.sleep(0.25)
        assert recorder.finish()
        recorder.thread.join()
        return path

    settings = dict(load("recording"), depth_views=[], fps=10)
    recorder = Recorder(recorded_views(), simulated_rows, tmp_path / "data", settings)
    path = episode(recorder)
    assert recorder.status()["episodes"] == 1
    assert LeRobotDataset("simulated", root=path).num_episodes == 1  # Readable while the recorder still runs.
    recorder.begin("wave")
    time.sleep(0.25)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(recorder.dataset.writer, "_save_episode_video", fail)  # After the rows were written.
    assert recorder.finish()
    recorder.thread.join()
    status = recorder.status()
    assert status["state"] == "idle" and status["error"] == "Episode not saved: disk full"
    with pytest.raises(ValueError, match="restart the recorder"):
        recorder.begin("wave")
    monkeypatch.undo()
    recorder.close()
    restarted = Recorder(recorded_views(), simulated_rows, tmp_path / "data", settings)
    episode(restarted)
    restarted.close()
    assert restarted.status()["error"] is None
    dataset = LeRobotDataset("simulated", root=path)
    assert dataset.num_episodes == 2 and len(dataset.hf_dataset) == dataset.num_frames  # No row of the failed save.
    assert [int(dataset[index]["index"]) for index in range(dataset.num_frames)] == list(range(dataset.num_frames))


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("fault", ["control process", "camera cache"])
def test_recorder_discards_an_episode_of_two_control_processes_or_of_a_failed_thread(tmp_path, fault, automatic_gc):
    """Rows of another control process than the episode started with, and an error that ends the recording
    thread, discard the episode instead of saving the frames before them."""
    from data_collection.recorder import Recorder
    from lerobot.datasets import LeRobotDataset

    state = dict(stream="a", broken=False)
    views = recorded_views()
    wrist = views["wrist"]

    def read_wrist():
        if state["broken"]:
            raise OSError("no coherent shared frame")
        return wrist()

    recorder = Recorder(dict(views, wrist=read_wrist), lambda last: simulated_rows(last, state["stream"]),
                        tmp_path / "data", dict(load("recording"), depth_views=[], fps=20))
    path = recorder.begin("wave")
    time.sleep(0.2)
    assert recorder.status()["frames"] > 0 and not gc.isenabled()
    state.update(stream="b") if fault == "control process" else state.update(broken=True)
    time.sleep(0.2)
    status = recorder.status()
    assert status["state"] == "idle" and status["frames"] == 0
    assert ("Another control process" if fault == "control process" else "no coherent shared frame") in status["error"]
    assert recorder.finish() and not recorder.thread.is_alive() and not recorder.finish()
    assert gc.isenabled() == automatic_gc
    recorder.close()
    assert LeRobotDataset.resume("simulated", root=path).meta.total_episodes == 0


def test_recorder_never_reuses_the_previous_feedback_after_a_read_failure(tmp_path, automatic_gc):
    """The second read failed during opening, while the preflight sample was still fresh."""
    from data_collection.recorder import Recorder
    from src.camera.cameras import StaleObservation

    rows = iter([simulated_rows(None), [dict(fresh=False, error="broken telemetry")]])
    recorder = Recorder(recorded_views(), lambda last: next(rows), tmp_path, dict(load("recording"), depth_views=[]))
    with pytest.raises(StaleObservation, match="broken telemetry"):
        recorder.begin("wave")
    assert gc.isenabled() == automatic_gc
    recorder.close()
    assert recorder.status()["state"] == "idle" and recorder.status()["frames"] == 0


def test_export_strides_a_recording_to_the_training_rate_and_keeps_each_episode_in_one_split(tmp_path):
    """Every third frame of a 30 Hz recording becomes a 10 Hz frame with its own state, command and task."""
    import json

    from lerobot.datasets import LeRobotDataset

    from data_collection.export import export
    from src.utils.dataset import TRAINING_SCHEMA
    from src.utils.dataset import features

    shapes = {"fixed": (48, 64), "alternate": (48, 64), "wrist": (48, 64)}
    recording = LeRobotDataset.create("real", 30, features(shapes), root=tmp_path / "real", robot_type="piper_x")
    for episode, task in enumerate(("hand over the tissue", "wait", "wave back")):
        for tick in range(9):
            values = np.full(7, episode + 0.01 * tick, np.float32)
            recording.add_frame({**{f"observation.images.{view}": np.full((48, 64, 3), 40 * episode + 60, np.uint8)
                                    for view in shapes},
                                 "observation.state": values, "action": values + 0.5, "task": task})
        recording.save_episode()
    recording.finalize()

    with pytest.raises(ValueError, match="does not divide"):
        export(tmp_path / "real", tmp_path / "bad", 20, action_source="servo_command")
    with pytest.raises(ValueError, match="not among the exported"):
        export(tmp_path / "real", tmp_path / "bad", 10, test_episodes=[1], episodes=[0, 2],
               action_source="servo_command")
    meta = tmp_path / "real/meta/info.json"
    original = meta.read_text()
    info = json.loads(original)
    info["features"]["action"]["names"].reverse()
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="in this order"):
        export(tmp_path / "real", tmp_path / "bad", 10, action_source="servo_command")
    assert not (tmp_path / "bad").exists()
    meta.write_text(original)
    manifest = export(tmp_path / "real", tmp_path / "set", 10, test_episodes=[1], action_source="servo_command")
    assert manifest == json.loads((tmp_path / "set/manifest.json").read_text())
    assert manifest["schema"] == TRAINING_SCHEMA and manifest["source"] == str(tmp_path / "real")
    assert (manifest["source_fps"], manifest["fps"], manifest["stride"]) == (30, 10, 3)
    assert [(row["source_episode"], row["episode"], row["frames"], row["task"])
            for row in manifest["splits"]["train"]] == [(0, 0, 3, "hand over the tissue"), (2, 1, 3, "wave back")]
    assert [(row["source_episode"], row["frames"]) for row in manifest["splits"]["test"]] == [(1, 3)]

    train = LeRobotDataset("set_train", root=tmp_path / "set/train")
    test = LeRobotDataset("set_test", root=tmp_path / "set/test")
    assert (train.fps, train.num_episodes, train.num_frames, train.meta.robot_type) == (10, 2, 6, "piper_x")
    assert (test.fps, test.num_episodes, test.num_frames) == (10, 1, 3)
    assert train.features["action"]["names"] == recording.features["action"]["names"]
    # Exported frame k is recorded frame 3 k: state 0.00, 0.03, 0.06 of episode 0, then episode 2.
    np.testing.assert_allclose([float(train[index]["observation.state"][0]) for index in range(6)],
                               [0.0, 0.03, 0.06, 2.0, 2.03, 2.06], atol=1e-6)
    np.testing.assert_allclose(float(train[4]["action"][6]), 2.53, atol=1e-6)
    assert train[3]["task"] == "wave back" and test[0]["task"] == "wait"
    picture = test[0]["observation.images.wrist"]
    assert picture.shape == (3, 48, 64) and abs(float(picture.mean()) * 255 - 100) < 4


BAD_ROWS = {"NaN action": dict(action=np.array([0.1] * 6 + [np.nan], np.float32)),
            "infinite state": {"observation.state": np.array([np.inf] + [0.1] * 6, np.float32)},
            "second task": dict(task="wait")}


def episode_with(shapes: dict, ticks: int, bad: dict, bad_tick: int = 1) -> list[dict]:
    """Return an episode of the task "wave" whose row `bad_tick` holds the values of `bad`."""
    row = {**{f"observation.images.{view}": np.full((*shape, 3), 80, np.uint8) for view, shape in shapes.items()},
           "observation.state": np.full(7, 0.1, np.float32), "action": np.full(7, 0.2, np.float32), "task": "wave"}
    return [dict(row, **(bad if tick == bad_tick else {})) for tick in range(ticks)]


@pytest.mark.parametrize("fault", BAD_ROWS)
def test_export_refuses_a_bad_source_row_even_on_a_skipped_tick(tmp_path, fault):
    """One NaN command made a training set's mean NaN, and a changed label left a manifest naming only the last.
    A recording of another program is refused before anything is written; its other episodes stay exportable."""
    from data_collection.export import export
    from lerobot.datasets import LeRobotDataset
    from src.utils.dataset import features

    shapes = {"fixed": (48, 64), "alternate": (48, 64), "wrist": (48, 64)}
    source = tmp_path / "external"
    recording = LeRobotDataset.create("external", 30, features(shapes), root=source, robot_type="piper_x")
    for bad in ({}, BAD_ROWS[fault]):
        for frame in episode_with(shapes, 6, bad):  # A stride of 3 skips the bad tick 1.
            recording.add_frame(frame)
        recording.save_episode()
    recording.finalize()
    before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}

    problem = "More than one task" if fault == "second task" else "Non-finite state or action"
    with pytest.raises(ValueError, match=f"{problem} in episode 1 of"):
        export(source, tmp_path / "set", 10, action_source="policy_target")
    assert not (tmp_path / "set").exists()
    manifest = export(source, tmp_path / "set", 10, episodes=[0], action_source="policy_target")
    assert [row["task"] for row in manifest["splits"]["train"]] == ["wave"]
    assert {path: path.read_bytes() for path in source.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("fault", BAD_ROWS)
def test_simulation_with_a_bad_row_is_not_saved_and_leaves_a_closed_dataset(tmp_path, fault):
    """The bad episode is refused with its temporary pictures removed; the episode before it stays readable."""
    from data_collection.recorder import write_simulation
    from lerobot.datasets import LeRobotDataset
    from src.utils.dataset import view_shapes

    shapes = {view: size for view, (_, size) in view_shapes().items()}
    problem = "More than one task" if fault == "second task" else "Non-finite state or action"
    with pytest.raises(ValueError, match=f"{problem} in episode 1 of"):
        write_simulation([episode_with(shapes, 3, {}), episode_with(shapes, 3, BAD_ROWS[fault])], 20, tmp_path)
    dataset = LeRobotDataset("simulated", root=tmp_path / "simulated", video_backend="pyav")
    assert dataset.num_episodes == 1 and len(dataset.hf_dataset) == 3 and dataset[2]["task"] == "wave"
    assert not list(tmp_path.rglob("*.png"))


def test_export_requires_the_action_source_on_the_command_line_and_in_python(tmp_path, monkeypatch, capsys):
    """Recorded policy targets exported without a declaration were labelled as servo commands."""
    from data_collection.export import export
    from data_collection.recorder import write_simulation
    from scripts.data_collection import export as command
    from src.utils.dataset import ACTION_SOURCES, view_shapes

    shapes = {view: size for view, (_, size) in view_shapes().items()}
    source = write_simulation([episode_with(shapes, 2, {})], 20, tmp_path)
    with pytest.raises(TypeError, match="action_source"):
        export(source, tmp_path / "undeclared", 10)
    monkeypatch.setattr(command, "REFINED_DIR", tmp_path)
    arguments = ["export", str(source), str(tmp_path / "undeclared")]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit):
        command.main()
    assert "--action-source" in capsys.readouterr().err and not (tmp_path / "undeclared").exists()
    for declared in ACTION_SOURCES:
        monkeypatch.setattr("sys.argv", [*arguments[:2], str(tmp_path / declared), "--action-source", declared])
        command.main()
        assert json.loads((tmp_path / declared / "manifest.json").read_text())["action_source"] == declared


def test_restart_refuses_an_episode_interrupted_before_finalize(tmp_path, monkeypatch):
    """The counters can advance while the last episode is still buffered; never append into the gap."""
    import shutil
    from data_collection.recorder import Recorder

    settings = dict(load("recording"), depth_views=[], fps=10)
    recorder = Recorder(recorded_views(), simulated_rows, tmp_path / "work", settings)
    path = recorder.begin("wave")
    time.sleep(0.21)
    recorder.finish()
    recorder.thread.join()
    recorder.begin("wave")
    original = recorder.dataset.finalize
    snapshot = tmp_path / "snapshot"

    def interrupted():
        assert recorder.status()["episodes"] == 1
        shutil.copytree(path, snapshot / path.name)
        original()

    monkeypatch.setattr(recorder.dataset, "finalize", interrupted)
    time.sleep(0.21)
    recorder.finish()
    recorder.close()
    assert recorder.status()["episodes"] == 2
    restarted = Recorder(recorded_views(), simulated_rows, snapshot, settings)
    with pytest.raises(ValueError, match="Incomplete recording"):
        restarted.begin("wave")
    assert restarted.dataset is None


def test_restart_refuses_pictures_of_a_killed_recording_and_leaves_them(tmp_path):
    """The pictures of a killed episode carry the next episode's index. Observed: a new episode of 16 rows was
    encoded with them into a video of 366 frames."""
    import shutil
    from data_collection.recorder import Recorder, create_dataset
    from src.utils.dataset import ROBOT_TYPES, view_shapes

    settings = dict(load("recording"), depth_views=[], fps=10)
    # The offline writer still stages PNG files. Reproduce the interrupted layout with a real writer.
    path = tmp_path / "work" / settings["datasets"]["simulated"]
    shapes = {view: size for view, (_, size) in view_shapes().items()}
    dataset = create_dataset(path, settings["fps"], ROBOT_TYPES[True], shapes)
    images = {f"observation.images.{key}": np.zeros((*shape, 3), np.uint8) for key, shape in shapes.items()}
    dataset.add_frame({**images, "observation.state": np.zeros(7, np.float32), "action": np.zeros(7, np.float32),
                       "task": "wave"})
    dataset.writer.stop_image_writer()
    killed = tmp_path / "killed"
    shutil.copytree(path, killed / path.name)
    dataset.finalize()
    before = {file: file.read_bytes() for file in killed.rglob("*") if file.is_file()}
    assert any(file.suffix == ".png" for file in before)
    restarted = Recorder(recorded_views(), simulated_rows, killed, settings)
    try:
        with pytest.raises(ValueError, match="interrupted episode"):
            restarted.begin("wave")
    finally:
        restarted.close()
    assert {file: file.read_bytes() for file in killed.rglob("*") if file.is_file()} == before


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("fault", [None, OSError("disk full"), KeyboardInterrupt()],
                         ids=["saved", "disk full", "encoder interrupted"])
def test_recorder_service_stop_saves_beside_an_idle_client_and_fails_with_the_save(tmp_path, monkeypatch, fault):
    """A client that sends nothing cannot hold the stop, no start follows the last save, and a lost episode ends
    the service with an error. An encoder that gets SIGINT raises KeyboardInterrupt in the saving thread."""
    import socket
    from data_collection.client import request_json
    from data_collection.recorder import Recorder
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_writer import DatasetWriter
    from scripts.data_collection import recorder as service

    interrupt, servers, recorders, outcome = threading.Event(), [], [], []

    class Server(service.ThreadingHTTPServer):
        """The service's server; the event stands for the unit's SIGINT, which ends serve_forever."""
        def __init__(self, *args):
            super().__init__(*args)
            servers.append(self)

        def service_actions(self):
            if interrupt.is_set():
                raise KeyboardInterrupt

    def make_recorder(*args):
        settings = dict(load("recording"), depth_views=[], fps=10)
        recorders.append(Recorder(recorded_views(), simulated_rows, tmp_path, settings))
        return recorders[0]

    def run():
        try:
            service.main()
            outcome.append(None)
        except SystemExit as error:
            outcome.append(error.code)

    def fail(*args, **kwargs):
        raise fault

    monkeypatch.setitem(load("ports"), "recorder", 0)
    monkeypatch.setattr(service, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(service, "Recorder", make_recorder)
    if fault is not None:
        monkeypatch.setattr(DatasetWriter, "_save_episode_video", fail)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline_s = time.monotonic() + 10
    while not servers:
        assert thread.is_alive() and time.monotonic() < deadline_s, "the service did not open its port"
        time.sleep(0.01)
    port = servers[0].server_address[1]
    with socket.create_connection(("127.0.0.1", port)):
        assert request_json(f"http://127.0.0.1:{port}/start", dict(label="wave"), timeout=20)["ok"]
        time.sleep(0.25)
        interrupt.set()
        thread.join(15)
        assert not thread.is_alive()
    with pytest.raises(ValueError, match="stopping"):
        recorders[0].begin("wave")
    if fault is None:
        assert outcome == [None] and LeRobotDataset("simulated", root=tmp_path / "simulated").num_episodes == 1
    else:
        reason, exit_reason = (("disk full", "(OSError: disk full)") if isinstance(fault, OSError) else
                               ("KeyboardInterrupt", "(KeyboardInterrupt)"))
        assert recorders[0].status()["error"] == f"Episode not saved: {reason}" and exit_reason in outcome[0]


@pytest.mark.parametrize("failure", [TypeError, ValueError])
def test_collection_propagates_policy_errors_after_closing_the_arm(failure):
    """A broken policy fails the caller even when the control worker is already done."""
    from types import SimpleNamespace
    from scripts.data_collection.collect import Collection

    closed = threading.Event()

    class Session(Collection):
        def serve(self):
            self.leave.wait(0.01)

    def broken(state, now_s):
        raise failure("broken policy")

    arm = SimpleNamespace(row={}, close=closed.set, require_running=lambda: None)
    session = Session(arm, SimpleNamespace(period_s=0.005, act=broken), "wave")
    with pytest.raises(failure, match="broken policy"):
        session.run()
    assert closed.is_set()


def test_leader_resume_does_not_depend_on_alignment_distance():
    """A single alignment request clears the fault once, even if no planned move is required."""
    from types import SimpleNamespace
    from scripts.data_collection.collect import LeaderCollection
    from src.robot.arm import waypoint

    calls = []
    pose = np.zeros(6)
    action = waypoint(pose, None, "teleop", 0.0, 0.1)
    leader = SimpleNamespace(period_s=0.005, act=lambda state, now: action)
    arm = SimpleNamespace(resume=lambda: calls.append("resume"))
    session = LeaderCollection(arm, leader, "cup")
    session.enter()
    session.act(dict(measured_rad=pose, fault="tracking"), 0.0)
    session.act(dict(measured_rad=pose, fault=None), 0.005)
    assert session.act(dict(measured_rad=pose, fault=None), 0.01) is action
    assert calls == ["resume"]


def test_simulation_round_trip_keeps_native_ticks_and_action_origin(tmp_path):
    """An offline simulation writes at its own rate. Training keeps the paired rows and their provenance."""
    from data_collection.export import export
    from data_collection.recorder import write_simulation
    from bench.recipe import admit_dataset, contract
    from lerobot.datasets import LeRobotDataset
    from src.utils.dataset import observation, view_shapes

    images = {key: np.full((*size, 3), 80, np.uint8) for key, (_, size) in view_shapes().items()}

    def episode(task):
        for tick in range(5):
            state = observation(images, [tick / 100] * 6, 0.04)
            yield dict(state, task=task, action=np.array([0.1 + tick / 100] * 6 + [0.03], np.float32))

    path = write_simulation([episode("first"), episode("second")], 20, tmp_path / "original")
    assert path == tmp_path / "original/simulated"
    with pytest.raises(FileExistsError):
        write_simulation([episode("overwrite")], 20, tmp_path / "original")
    output = tmp_path / "refined/set"
    manifest = export(path, output, 10, test_episodes=[1], action_source="policy_target")
    assert (manifest["source_fps"], manifest["stride"], manifest["action_source"]) == (20, 2, "policy_target")
    assert manifest["splits"]["test"][0]["source_episode"] == 1
    train = LeRobotDataset("set_train", root=output / "train", video_backend="pyav")
    assert train.num_frames == 3 and train.meta.robot_type == "piper_x_simulated"
    for index, tick in enumerate((0, 2, 4)):
        row = train[index]
        assert row["task"] == "first"
        np.testing.assert_allclose(row["observation.state"], [tick / 100] * 6 + [0.04])
        np.testing.assert_allclose(row["action"], [0.1 + tick / 100] * 6 + [0.03])
    config = load("bench")
    info = admit_dataset(output / "train", config["data"])
    assert contract(config, info, output / "train", "scenario")["action_source"] == "policy_target"


def test_camera_cache_feeds_identical_rgb_and_measurements_to_recorder_and_policy(tmp_path, monkeypatch):
    """The local servo and its telemetry use different keys but describe the same camera/state sample."""
    from data_collection.recorder import Recorder
    from scripts.bench.run_policy import observations
    from src.camera.camera import publish_shared
    from src.camera.cameras import cache_readers

    for name, camera in load("camera")["cameras"].items():
        monkeypatch.setitem(camera, "cache", str(tmp_path / name))
        data = np.full((camera["height"], camera["width"], 3), [15, 90, 200], np.uint8)
        publish_shared(data, dict(sequence=1, received_monotonic_s=time.monotonic()), tmp_path / name)
    recorder = Recorder(cache_readers(), simulated_rows, tmp_path, dict(load("recording"), depth_views=[]))
    row = servo_row(time.monotonic())
    with observations("cameras") as observe:
        observed = observe(row)
    recorded = recorder._frame(simulated_rows(None)[0])
    assert recorded.keys() == observed.keys() | {"action", "sensors"}
    for key, value in observed.items():
        np.testing.assert_array_equal(value, recorded[key])
        if key.startswith("observation.images."):
            np.testing.assert_array_equal(value[0, 0], [200, 90, 15])
    np.testing.assert_allclose(recorded["action"], [0.2] * 6 + [0.01])


def test_leader_stop_does_not_wait_for_the_recorder(monkeypatch):
    """The terminal processes Stop while the recorder still holds the status request."""
    import io
    from types import SimpleNamespace
    from scripts.data_collection import collect

    blocked, release = threading.Event(), threading.Event()

    def status():
        blocked.set()
        assert release.wait(3)
        return dict(recording=dict(state="idle", error=None))

    monkeypatch.setattr(collect.recorder_client, "status", status)
    monkeypatch.setattr(collect.sys, "stdin", io.StringIO("s\n"))
    monkeypatch.setattr(collect.select, "select", lambda *args: ([collect.sys.stdin], [], []))
    session = collect.LeaderCollection(None, SimpleNamespace(period_s=0.005), "stop")
    thread = threading.Thread(target=session.recorder_loop)
    thread.start()
    try:
        assert blocked.wait(2)
        session.serve()
        assert session.stopping.is_set() and not release.is_set()
    finally:
        session.leave.set()
        release.set()
        thread.join()


def test_named_recordings_append_independently_and_replay_by_name(tmp_path, monkeypatch):
    from urllib.parse import quote

    from data_collection.recorder import Recorder
    from scripts.data_collection import recorder as service
    from webpage.station import app, replay

    monkeypatch.setattr(replay, "ORIGINAL_DIR", tmp_path)
    page = app.create_app().test_client()
    settings = dict(load("recording"), depth_views=[], fps=10)
    recorder = Recorder(recorded_views(), simulated_rows, tmp_path, settings)
    for invalid in ("..", "/tmp/trial", "parent/trial", "real"):
        with pytest.raises(ValueError):
            recorder.begin("Reach", invalid)
    # A discarded episode keeps its writer open. The same name must still keep arm types separate.
    recorder._open(True, "Session A")
    with pytest.raises(ValueError, match="another arm"):
        recorder._open(False, "Session A")
    for name, task in (("Session A", "Reach"), ("Session B", "Hold"), ("Session A", "Wait")):
        result = service.handle(recorder, "POST", "/start", dict(label=task, dataset=name))
        assert Path(result["path"]) == tmp_path / name
        time.sleep(0.25)
        recorder.finish()
        recorder.thread.join()
        assert recorder.status()["error"] is None
    recorder.close()
    assert page.get("/episodes").json["datasets"] == {"Session A": 2, "Session B": 1}
    for name, index, task in (("Session A", 0, "Reach"), ("Session A", 1, "Wait"), ("Session B", 0, "Hold")):
        url = f"/episodes/{quote(name)}/{index}"
        clip = page.get(url).json
        assert clip["sensors"] and clip["task"] == task and clip["frames"] >= 2
        sample = page.get(url + "/sensors/1").json["sample"]
        assert sample["frame_index"] == 1 and sample["arm"]["simulation"]
        assert sample["arm"]["joint_positions_rad"] == [0.1] * 6
        with page.get(clip["videos"]["fixed"]["url"], headers={"Range": "bytes=0-3"}) as reply:
            assert reply.status_code == 206 and len(reply.data) == 4
