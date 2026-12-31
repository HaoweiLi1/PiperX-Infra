"""Checks of the shared core: CAN link, the servo control base (servo, motion, collision, arm
SDK adapter, IK, arm check), leader-arm and Quest 3 teleoperation and cameras, against synthetic feedback
(no device).

    pytest tests/test_infra.py [-k "name words"]
"""

import copy
import dataclasses
import functools
import json
import mujoco
import numpy as np
import cv2
import pytest
import time
from scipy.spatial.transform import Rotation
from types import SimpleNamespace as S

from src.robot.arm import JointBlock, MockArm, waypoint
from src.robot.model import arm_xml
from src.robot.telemetry import read_servo_rows
from src.utils.config import load
from src.robot.arm import JOINTS


def test_camera_route_serves_only_a_fresh_picture_of_a_known_camera(tmp_path, monkeypatch):

    from flask import Flask

    from webpage.station import app as cameras
    from src.camera.camera import publish_shared

    for name in cameras.CAMERAS:
        monkeypatch.setitem(cameras.CAMERAS, name, dict(cameras.CAMERAS[name], cache=str(tmp_path / name)))
    app = Flask(__name__)
    cameras.install_camera_routes(app)
    client = app.test_client()
    assert client.get("/camera/unknown/frame").status_code == 404
    assert client.get("/camera/dabai/frame").status_code == 503
    meta = dict(sequence=0, stream_id="s", received_monotonic_s=time.monotonic())
    publish_shared(np.zeros((8, 8, 3), np.uint8), meta, tmp_path / "dabai")
    frame = client.get("/camera/dabai/frame")
    assert frame.status_code == 200 and frame.mimetype == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_COLOR).shape == (8, 8, 3)
    body = json.loads(frame.headers["X-Frame"])
    assert (body["width"], body["height"]) == (8, 8)
    assert 0 <= body["age_s"] < 1
    stale = dict(meta, sequence=1, received_monotonic_s=time.monotonic() - 60.0)
    publish_shared(np.zeros((8, 8, 3), np.uint8), stale, tmp_path / "dabai")
    assert client.get("/camera/dabai/frame").status_code == 503


def _calibration_camera() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return intrinsics, distortion and base_link place of a camera above the far side of the desk."""
    matrix = np.array([[610.0, 0, 640], [0, 610, 400], [0, 0, 1]])
    place = np.eye(4)
    place[:3, :3] = Rotation.from_euler("xyz", [-125, 0, -90], degrees=True).as_matrix()
    place[:3, 3] = [-0.22, -0.1, 0.82]
    return matrix, np.array([0.02, -0.03, 0.0005, -0.0003, 0.0]), place


def _calibration_samples(solver, camera, board, correction_rad, count=16) -> list[dict]:
    """Return samples of poses in which the whole board faces the camera, with 0.2 pixel noise."""
    rng = np.random.default_rng(4)
    samples = []
    while len(samples) < count:
        joints = rng.uniform(solver.chain.lower, solver.chain.upper)
        seen = np.linalg.inv(camera) @ solver.arm(joints + correction_rad) @ board
        points = solver.board.points @ seen[:3, :3].T + seen[:3, 3]
        middle = points.mean(0)
        if not 0.3 < middle[2] < 0.55 or seen[:3, 2] @ middle / np.linalg.norm(middle) < 0.75:
            continue
        pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), solver.k, solver.distortion)[0].reshape(-1, 2)
        if (pixels < 30).any() or (pixels > [1250, 770]).any():
            continue
        samples.append(dict(sample_id=len(samples) + 1, split="calibration" if len(samples) < 12 else "holdout",
                            corners=(pixels + rng.normal(0, 0.2, pixels.shape)).tolist(),
                            ids=list(range(len(pixels))), joint_positions_rad=joints.tolist()))
    return samples


def test_hand_eye_finds_the_camera_and_exposes_wrong_kinematics_on_holdout():
    from src.camera.board import Board
    from src.camera.calibration import HandEye

    matrix, distortion, camera = _calibration_camera()
    solver = HandEye(True, matrix, distortion, Board(load("camera")["board"]))
    board = np.eye(4)
    board[:3, :3] = Rotation.from_euler("x", -90, degrees=True).as_matrix()
    board[:3, 3] = [-0.04, 0.05, 0.10]
    result = solver.solve(_calibration_samples(solver, camera, board, np.zeros(6)))
    assert result["validation_passed"] and result["parent_frame"] == "base_link"
    assert np.linalg.norm(np.subtract(result["T_reference_camera"], camera)[:3, 3]) < 0.004
    assert "joint_check" not in result
    # With J4 10 degrees off no place of the camera explains the checking poses.
    wrong = np.array([0, 0, 0, np.deg2rad(10), 0, 0])
    samples = _calibration_samples(solver, camera, board, wrong)
    result = solver.solve(samples)
    assert not result["validation_passed"] and result["heldout_max_error_m"] > 0.01
    assert "joint_check" not in result
    # The same recorded samples pass once the joint origin is corrected.
    solver.chain.offsets_rad = solver.chain.offsets_rad + wrong
    assert solver.solve(samples)["validation_passed"]
    with pytest.raises(ValueError, match="Record 12 poses"):
        solver.solve(samples[:10])


def test_calibration_board_is_printed_to_scale_and_found_in_a_picture():
    from src.camera.board import CUT_MARGIN_MM, PDF_PATH, PIXELS_PER_MM, Board, observe_board, page

    settings = load("camera")["board"]
    board, picture = Board(settings), page(settings)
    observation = observe_board(np.repeat(picture[..., None], 3, axis=2), board)
    assert observation["reason"] is None and sorted(observation["ids"]) == list(range(len(board.points)))
    printed = observation["corners"] / PIXELS_PER_MM / 1000
    expected = board.points[observation["ids"]][:, :2]
    np.testing.assert_allclose(printed - printed[0], expected - expected[0], atol=2e-5)
    assert PDF_PATH.is_file()
    # From the wrist camera's and the fixed camera's working distance, tilted, with the part outside the cut line grey.
    margin = CUT_MARGIN_MM / 1000
    (columns, rows), square = board.size, board.square_m
    corner = np.array([[-margin, -margin, 0], [columns * square + margin, -margin, 0],
                       [columns * square + margin, rows * square + margin, 0], [-margin, rows * square + margin, 0]])
    origin = observation["corners"][0] - board.points[observation["ids"][0]][:2] * 1000 * PIXELS_PER_MM
    source = (origin + corner[:, :2] * 1000 * PIXELS_PER_MM).astype(np.float32)
    plate = picture[int(source[0, 1]):int(source[2, 1]), int(source[0, 0]):int(source[2, 0])]
    matrix, _, _ = _calibration_camera()
    for distance in (0.30, 0.45):
        turn = Rotation.from_euler("xyz", [25, -20, 15], degrees=True).as_matrix()
        place = np.array([-0.05, 0.03, distance])
        pixels = (corner @ turn.T + place) @ matrix.T
        homography = cv2.getPerspectiveTransform(source - source[0], (pixels[:, :2] / pixels[:, 2:]).astype(np.float32))
        smooth = cv2.GaussianBlur(plate, (0, 0), distance * 1000 * PIXELS_PER_MM / matrix[0, 0] / 2)
        view = cv2.warpPerspective(smooth, homography, (1280, 800), borderValue=120)
        observation = observe_board(np.repeat(view[..., None], 3, axis=2), board)
        assert observation["reason"] is None, observation["reason"]
        seen = (board.points[observation["ids"]] @ turn.T + place) @ matrix.T
        assert np.abs(observation["corners"] - seen[:, :2] / seen[:, 2:]).max() < 0.7


def test_calibration_session_records_poses_and_writes_the_camera(tmp_path, monkeypatch):
    import shutil

    import yaml

    from src.camera import calibration
    from src.utils.paths import REPO_ROOT

    (tmp_path / "config").mkdir()
    shutil.copy(REPO_ROOT / "config/camera.yaml", tmp_path / "config/camera.yaml")
    matrix, distortion, camera = _calibration_camera()
    meta = dict(camera_id="alternate_gemini335l", device_info=dict(serial_number="s"), sequence=1, sdk_timestamp_us=1e6,
                received_monotonic_s=time.monotonic() + 100,
                calibration=dict(rgb=dict(fx=610.0, fy=610.0, cx=640.0, cy=400.0, width=1280, height=800),
                                 rgb_distortion=distortion.tolist()))
    monkeypatch.setattr(calibration, "MAX_IMAGE_AGE_S", 1e6)
    meta["received_monotonic_s"] = time.monotonic()
    session = calibration.CalibrationSession(
        lambda name: lambda: (np.zeros((800, 1280, 3), np.uint8), meta), tmp_path)
    assert session.state()["cameras"] == ["fixed_gemini335l", "dabai", "alternate_gemini335l"]
    session.command(dict(action="start", camera="alternate_gemini335l"))
    board = np.eye(4)
    board[:3, :3] = Rotation.from_euler("x", -90, degrees=True).as_matrix()
    board[:3, 3] = [-0.04, 0.05, 0.10]
    poses = iter(_calibration_samples(session.solver, camera, board, np.zeros(6), count=17))

    def settled(*_):
        """Return the next simulated picture as the capture would."""
        pose = next(poses)
        return (dict(rgb=np.zeros((8, 8, 3), np.uint8), color_stamp_us=pose["sample_id"] * 1e6),
                dict(corners=np.array(pose["corners"]), ids=np.array(pose["ids"])),
                dict(joints=pose["joint_positions_rad"], gripper_opening_m=0.0, stamp=0.0))

    monkeypatch.setattr(calibration, "capture_board", settled)
    for _ in range(16):
        session.command(dict(action="capture"))
    with pytest.raises(ValueError, match="All poses"):
        session.command(dict(action="capture"))
    session.command(dict(action="solve"))
    recorded = calibration.CalibrationSession.recorded(session.output)
    recorded.solve()
    assert recorded.result["heldout_max_error_m"] == pytest.approx(session.result["heldout_max_error_m"], rel=1e-3)
    session.command(dict(action="apply"))
    load.cache_clear()
    saved = yaml.safe_load((tmp_path / "config/camera.yaml").read_text())["cameras"]["alternate_gemini335l"]
    assert saved["calibration"]["extrinsics"]["method"] == "hand-eye"
    assert "device_info" not in saved["calibration"]
    assert recorded.profile["device_info"]["serial_number"] == "s"
    place = np.array(saved["calibration"]["extrinsics"]["T_reference_camera"])
    assert np.linalg.norm(place[:3, 3] - camera[:3, 3]) < 0.004
    assert session.state()["applied"] and not session.state()["active"]
    session.command(dict(action="verify", camera="alternate_gemini335l"))
    assert session.state()["verification"]["point_max_m"] < 0.004
    assert len(session.samples) == 16
    row = dict(fresh=True, simulation=False, joint_positions_rad=[0.0] * 6, received_monotonic_s=1.0)
    assert calibration.RobotReader(lambda: row).read()["joints"] == [0.0] * 6
    with pytest.raises(ValueError, match="simulated arm"):
        calibration.RobotReader(lambda: dict(row, simulation=True)).read()


def test_touch_calibration_keeps_probe_checks_and_new_images_out_of_fit(tmp_path, monkeypatch):
    import shutil

    from src.camera import calibration
    from src.camera.board import Board
    from src.robot.ik import Chain
    from src.utils.paths import REPO_ROOT

    (tmp_path / "config").mkdir()
    config = tmp_path / "config/camera.yaml"
    shutil.copy(REPO_ROOT / "config/camera.yaml", config)
    now = ServoClock()
    monkeypatch.setattr(calibration, "time", S(monotonic=now, time=now, sleep=now.sleep))
    k, distortion, _ = _calibration_camera()
    board = Board(load("camera")["board"])
    seen = calibration.homogeneous(Rotation.from_euler("xy", [18, -28], degrees=True).as_matrix(), [-0.04, -0.03, 0.4])
    xyz = board.points @ seen[:3, :3].T + seen[:3, 3]
    pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)
    observation = dict(corners=pixels, ids=np.arange(len(pixels)), reason=None)
    monkeypatch.setattr(calibration, "observe_board", lambda *_: observation)

    def camera(name):
        def read():
            return np.zeros((8, 8, 3), np.uint8), dict(
                camera_id=name, sequence=int(now() * 30), sdk_timestamp_us=now() * 1e6, received_monotonic_s=now(),
                calibration=dict(rgb=dict(fx=610, fy=610, cx=640, cy=400), rgb_distortion=distortion.tolist()),
            )
        return read

    chain = Chain.station()
    seed = np.deg2rad(load("policy")["ready_joints_deg"])
    tcp = chain.fk(seed)
    origin = tcp[:3, 3] + tcp[:3, 2] * 0.045 - board.points.mean(0)
    base_camera = calibration.homogeneous(np.eye(3), origin) @ np.linalg.inv(seen)
    reader = S(read=lambda: dict(joints=joints, stamp=now(), gripper_opening_m=0.01))
    session = calibration.CalibrationSession(camera, tmp_path, reader)
    args = dict(action="start", camera="fixed_gemini335l", method="touch-board", tip_offset_mm=45)
    with pytest.raises(ValueError, match="fixed camera"):
        session.command(dict(args, camera="dabai"))
    session.command(args)
    assert session.preview()[1] is observation
    for corner in [0, 2, 5, 3, 1, 4]:
        assert session.state()["next_corner_id"] == corner
        target = tcp.copy()
        target[:3, 3] += board.points[corner] - board.points.mean(0)
        if corner in (1, 4):
            turn = Rotation.from_euler("x", 15 if corner == 1 else -15, degrees=True)
            target[:3, :3] = tcp[:3, :3] @ turn.as_matrix()
            target[:3, 3] += (tcp[:3, 2] - target[:3, 2]) * 0.045
        joints = chain.solve(target, seed, rotation_weight=0.1, max_evaluations=100).x
        session.command(dict(action="capture"))
    session.command(dict(action="solve"))
    np.testing.assert_allclose(session.result["T_reference_camera"], base_camera, atol=5e-5)
    assert session.result["heldout_max_error_m"] < 1e-5
    assert session.result["pose_margin_px"] > 0
    wrong = session.solver.solve_touch(session.samples, dict(session.touch, tip_offset_mm=15))
    assert wrong["heldout_max_error_m"] > 0.005 and not wrong["validation_passed"]
    assert wrong["repeat_error_m"] < 1e-5
    recorded = calibration.CalibrationSession.recorded(session.output)
    recorded.solve()
    np.testing.assert_allclose(recorded.result["T_reference_camera"], base_camera, atol=5e-5)
    session.command(dict(action="undo"))
    assert session.state()["next_corner_id"] == 4 and session.result is None
    joints = seed  # The last check point is now 11 mm off. It must have no influence on the fitted camera.
    session.command(dict(action="capture"))
    session.command(dict(action="solve"))
    assert session.result["heldout_max_error_m"] == pytest.approx(0.011, abs=1e-5)
    assert not session.result["validation_passed"]
    np.testing.assert_allclose(session.result["T_reference_camera"], base_camera, atol=5e-5)
    session.command(dict(action="apply"))
    saved = config.read_bytes()
    verify = dict(action="verify", camera=args["camera"])
    session.command(verify)
    assert session.state()["verification"]["validation_passed"]
    observation = dict(observation, corners=pixels + [30, 0])
    session.command(verify)
    assert not session.state()["verification"]["validation_passed"]
    assert config.read_bytes() == saved
    # Another process can update the applied camera block while the page stays open.
    assert session.state()["calibration_methods"] == {args["camera"]: "touch-board"}
    shutil.copy(REPO_ROOT / "config/camera.yaml", config)
    assert session.state()["calibration_methods"] == {}
    with pytest.raises(ValueError, match="Apply a calibration"):
        session.command(verify)


def test_can_link_reports_a_missing_a_down_and_an_up_interface(tmp_path):
    from src.robot.can_link import CanLink, arm_connection

    link = CanLink("can9", root=tmp_path)
    assert arm_connection(link.state(), None, False)["status"] == "no_adapter"
    (tmp_path / "can9/statistics").mkdir(parents=True)
    (tmp_path / "can9/statistics/rx_packets").write_text("0\n")
    (tmp_path / "can9/operstate").write_text("down\n")
    assert arm_connection(link.state(), None, False)["status"] == "can_down"
    (tmp_path / "can9/operstate").write_text("up\n")
    assert arm_connection(link.state(), None, False)["status"] == "checking"


def test_the_arm_contract_keeps_its_fields_under_its_name():
    """Policies, arm drivers and the recorder depend on these names; changing them needs a new contract name."""
    import inspect

    from src.robot import arm

    def names(kind):
        return [field.name for field in dataclasses.fields(kind)]

    assert arm.CONTRACT == "piperx-infra-arm"
    assert arm.SOURCES == ("teleop", "policy", "program", "check")
    assert names(arm.ArmState) == ["joints_rad", "gripper_m", "stamp_s", "velocities_rad_s", "efforts_nm",
                                   "gripper_force_n", "gripper_enabled", "fault"]
    assert names(arm.Action) == ["joints_rad", "gripper_m", "source", "start_s", "valid_s", "period_s",
                                 "velocity_rad_s", "planned", "freeze", "details"]
    assert list(inspect.signature(arm.Policy.act).parameters) == ["self", "state", "now_s"]
    assert list(inspect.signature(arm.Arm.read).parameters) == ["self"]
    assert list(inspect.signature(arm.Arm.send).parameters) == ["self", "joints_rad", "gripper_m", "gripper_force_n"]
    assert "period_s" in arm.Policy.__annotations__


def test_the_infra_imports_no_application_and_the_applications_do_not_import_each_other():
    """`data_collection` and `bench` import `src` and never each other; `src` imports neither; none of the three
    imports scripts, tests or pages."""
    import ast

    from src.utils.paths import REPO_ROOT

    applications = ("data_collection", "bench")
    violations = []
    for package in ("src", *applications):
        for path in (REPO_ROOT / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                         else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                for name in names:
                    top = name.split(".")[0]
                    if (top in applications and top != package) or top in ("scripts", "tests", "webpage"):
                        violations.append(f"{path.relative_to(REPO_ROOT)} imports {name}")
    assert not violations, violations


# ---- Direct joint streaming (src.robot.servo) on the simulated arm; no CAN. ----


class ServoClock:
    """Manual clock shared by the servo and the simulated arm; sleeping advances it."""

    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class RecordingArm(MockArm):
    """Keep the commands only for assertions on individual servo ticks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent = []

    def send(self, joints_rad, gripper_m, gripper_force_n):
        super().send(joints_rad, gripper_m, gripper_force_n)
        self.sent.append((self.command.copy(), self.gripper_command, gripper_force_n))


def servo_on_mock(monkeypatch, tmp_path, *, lag_s=0.02):
    """Return a started servo on a simulated arm at a pose inside the limits, with its clock and rows."""
    from src.robot import servo as module

    clock = ServoClock()
    limits = np.array(module.joint_position_limits())
    home = limits.mean(axis=1)
    arm = RecordingArm(home, 0.02, lag_s=lag_s, clock=clock)
    rows = []
    servo = module.Servo(arm, rows.append, source="teleop", clock=clock, sleep=clock.sleep)
    servo.start()
    return module, servo, arm, clock, rows, home


def servo_ticks(servo, clock, count):
    """Run `count` ticks, advancing the clock by one period per tick."""
    for _ in range(count):
        servo.step()
        clock.sleep(servo.period_s)


def test_servo_pacer_never_sends_missed_ticks_back_to_back(monkeypatch, tmp_path):
    """After a late tick the next period starts from now: no burst of ticks catches up."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    pacer = module.Pacer(servo.period_s, servo.clock, servo.sleep)
    starts = []
    for index in range(20):
        starts.append(clock())
        if index == 5:
            clock.sleep(0.109)  # A stall like the one seen on the real arm
        pacer.wait()
    gaps = np.diff(starts)
    assert gaps.min() >= servo.period_s - 1e-9
    assert np.count_nonzero(gaps > servo.period_s + 1e-9) == 1
    # A sleep that wakes up late never leaves the next tick less than half a period later.
    rng = np.random.default_rng(0)
    monkeypatch.setattr(servo, "sleep", lambda seconds: clock.sleep(seconds + rng.uniform(0, 1.5) * servo.period_s))
    pacer, starts = module.Pacer(servo.period_s, servo.clock, servo.sleep), []
    for _ in range(400):
        starts.append(clock())
        pacer.wait()
    assert np.diff(starts).min() >= servo.period_s / 2 - 1e-9


def test_servo_limit_step_keeps_speed_and_acceleration_and_stops_on_the_goal():
    """Every tick stays inside both limits; from rest a fixed goal is reached exactly without passing it."""
    from src.robot.servo import limit_step

    rng = np.random.default_rng(0)
    speed, acceleration, dt = 0.7, 1.4, 0.02
    position, velocity = np.zeros(6), np.zeros(6)
    goal = rng.uniform(-1, 1, 6)
    for tick in range(600):
        if tick in (40, 90):  # A goal that jumps mid-motion, as teleoperation targets do.
            goal = rng.uniform(-1, 1, 6)
        previous_position, previous_velocity = position, velocity
        position, velocity = limit_step(position, velocity, goal, 0.0, speed, acceleration, dt,
                                        np.tile([-1.0, 1.0], (6, 1)))
        assert np.all(np.abs(velocity) <= speed + 1e-12)
        assert np.all(np.abs(velocity - previous_velocity) <= acceleration * dt + 1e-12)
        np.testing.assert_allclose(position, previous_position + velocity * dt)
    np.testing.assert_allclose(position, goal, atol=1e-9)
    np.testing.assert_allclose(velocity, 0, atol=1e-9)
    start, goal = position, rng.uniform(-1, 1, 6)
    for _ in range(400):
        position, velocity = limit_step(position, velocity, goal, 0.0, speed, acceleration, dt,
                                        np.tile([-1.0, 1.0], (6, 1)))
        assert np.all((goal - position) * (goal - start) >= -1e-12)
    np.testing.assert_allclose(position, goal, atol=1e-12)


def test_servo_keeps_up_with_a_moving_waypoint_inside_the_limits(monkeypatch, tmp_path):
    """A waypoint that says how fast it moves is followed without lag; without that the command trails behind."""
    behind = {}
    for moving in (False, True):
        module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
        speed = np.array([0.5 * servo.max_speed, 0, 0, 0, 0, 0])
        for tick in range(120):
            goal = home + speed * tick * servo.period_s - [0.5, 0, 0, 0, 0, 0]
            servo.set_action(waypoint(goal, 0.02, "teleop", clock(), 0.1, velocity_rad_s=speed if moving else None))
            servo_ticks(servo, clock, 1)
        # The command of a tick is where the waypoint will be one tick later.
        behind[moving] = abs(goal[0] + speed[0] * servo.period_s - servo.command[0])
        velocity = np.diff([row["command_rad"] for row in rows], axis=0) / servo.period_s
        assert np.abs(velocity).max() <= servo.max_speed + 1e-9
        assert np.abs(np.diff(velocity, axis=0)).max() / servo.period_s <= servo.max_acceleration + 1e-6
    assert behind[True] < np.deg2rad(0.1) < np.deg2rad(5) < behind[False]


def test_action_interpolates_its_waypoints_runs_out_and_is_validated_as_a_whole(monkeypatch, tmp_path):
    """Waypoint i is due one period after waypoint i - 1; a chunk with one bad waypoint is refused entirely."""
    from src.robot.arm import Action

    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    joints = home + np.arange(3)[:, None] * 0.1
    chunk = Action(joints, np.array([0.0, 0.02, 0.04]), "policy", 10.0, 0.3, period_s=0.1)
    np.testing.assert_allclose(chunk.at(9.0).joints_rad, joints[0])
    np.testing.assert_allclose(chunk.at(10.15).joints_rad, (joints[1] + joints[2]) / 2)
    assert chunk.at(10.15).gripper_m == pytest.approx(0.03)
    np.testing.assert_allclose(chunk.at(10.49).joints_rad, joints[2])
    assert chunk.at(10.51) is None
    bad = joints.copy()
    bad[2, 1] = servo.joint_limits[1, 1] + 0.01
    for wrong, reason in ((dict(joints_rad=bad), "model limits"), (dict(joints_rad=joints * np.nan), "finite"),
                          (dict(gripper_m=np.array([0.0, 0.2, 0.0])), "openings"), (dict(source="gamepad"), "Unknown"),
                          (dict(gripper_m=np.zeros(2)), "one length"), (dict(period_s=0.0), "positive period")):
        with pytest.raises(ValueError, match=reason):
            servo.set_action(dataclasses.replace(chunk, **wrong))
    assert servo.action is None


def test_servo_timestamps_the_command_after_the_feedback_it_uses(monkeypatch, tmp_path):
    """A feedback timestamp obtained during read() cannot be in the command's future."""
    _, servo, arm, clock, _, _ = servo_on_mock(monkeypatch, tmp_path)
    read = arm.read

    def delayed_read():
        clock.sleep(0.001)
        return read()

    monkeypatch.setattr(arm, "read", delayed_read)
    row = servo.step()
    assert row["t_s"] == row["feedback_stamp_s"] == clock()


def test_servo_follows_the_latest_action_and_records_its_source(monkeypatch, tmp_path):
    """The arm holds until an action arrives; a newer one takes over at once, also from another source."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo_ticks(servo, clock, 3)
    assert {row["hold"] for row in rows} == {"no target"} and len(arm.sent) == 3
    np.testing.assert_allclose(arm.sent[-1][0], home)
    goal = home + 0.2
    for _ in range(200):
        servo.set_action(waypoint(goal, 0.05, "teleop", clock(), 0.1))
        servo_ticks(servo, clock, 1)
    following = [row for row in rows if row["hold"] is None]
    assert following and {row["source"] for row in following} == {"teleop"}
    np.testing.assert_allclose(servo.command, goal, atol=1e-9)
    np.testing.assert_allclose(arm.read().joints_rad, goal, atol=1e-3)
    assert servo.gripper_command == pytest.approx(0.05)
    commands = np.array([row["command_rad"] for row in rows])
    speeds = np.abs(np.diff(commands, axis=0)) / servo.period_s
    assert speeds.max() <= servo.max_speed + 1e-9
    assert np.abs(np.diff(speeds, axis=0)).max() / servo.period_s <= servo.max_acceleration + 1e-6
    servo.set_action(waypoint(home, 0.05, "policy", clock(), 0.1))
    servo_ticks(servo, clock, 2)
    assert rows[-1]["hold"] is None and rows[-1]["source"] == "policy"


@pytest.mark.parametrize("reason", ["expired target", "stale feedback"])
def test_servo_brakes_to_rest_and_holds_on_lost_input(monkeypatch, tmp_path, reason):
    """An expired target or stale feedback brakes within the limit and keeps sending the pose."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + 0.5, 0.02, "teleop", clock(), 0.4))
    servo_ticks(servo, clock, 15)
    assert np.abs(servo.velocity).max() > 0
    if reason == "stale feedback":
        fresh = arm.read()
        monkeypatch.setattr(arm, "read", lambda: fresh)
        clock.sleep(servo.feedback_max_age_s + servo.period_s)
    else:
        clock.sleep(0.4)
    sent = len(arm.sent)
    servo_ticks(servo, clock, 60)
    held = rows[-60:]
    assert {row["hold"] for row in held} == {reason} and len(arm.sent) == sent + 60
    commands = np.array([row["command_rad"] for row in held])
    speeds = np.abs(np.diff(commands, axis=0)) / servo.period_s
    assert np.abs(np.diff(speeds, axis=0)).max() / servo.period_s <= servo.max_acceleration + 1e-6
    np.testing.assert_array_equal(commands[-1], commands[-2])
    assert not np.any(servo.velocity)
    assert np.all(commands[-1] < home + 0.5)


def test_servo_tracking_error_holds_until_resume_restarts_from_feedback(monkeypatch, tmp_path):
    """A command the arm does not follow faults and holds; Resume continues from the measured joints."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    monkeypatch.setattr(arm, "send", lambda joints, gripper, force: None)  # The arm ignores commands.
    beyond = home + [1.5 * servo.path_tolerance, 0, 0, 0, 0, 0]
    for _ in range(200):
        servo.set_action(waypoint(beyond, 0.02, "program", clock(), 0.1))
        servo_ticks(servo, clock, 1)
    assert servo.fault is not None and "Tracking error" in rows[-1]["hold"]
    assert not np.any(servo.velocity)
    # The command returned to the measured joints: nothing keeps pushing the blocked arm.
    np.testing.assert_allclose(servo.command, home)
    np.testing.assert_allclose(rows[-1]["command_rad"], home)
    servo.resume()
    np.testing.assert_allclose(servo.command, home)
    servo_ticks(servo, clock, 1)
    assert servo.fault is None and rows[-1]["hold"] == "no target"


def test_servo_holds_pose_and_grip_on_a_hardware_fault_until_resume(monkeypatch, tmp_path):
    """A fault the drivers or the gripper report brakes the arm to rest with the grip unchanged, until Resume."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + 0.5, 0.06, "teleop", clock(), 5.0))
    servo_ticks(servo, clock, 15)
    assert np.abs(servo.velocity).max() > 0
    read = arm.read
    monkeypatch.setattr(arm, "read", lambda: dataclasses.replace(read(), fault="gripper driver_overcurrent"))
    grip = servo.gripper_command
    servo_ticks(servo, clock, 60)
    assert servo.fault == "Arm hardware fault: gripper driver_overcurrent"
    assert {row["hold"] for row in rows[-60:]} == {servo.fault} and not np.any(servo.velocity)
    assert {row["command_gripper_m"] for row in rows[-60:]} == {grip}
    monkeypatch.setattr(arm, "read", read)
    servo.resume()
    servo_ticks(servo, clock, 1)
    assert servo.fault is None and rows[-1]["hold"] == "no target"


@pytest.mark.parametrize("source", ["teleop", "policy"])
def test_driver_block_at_speed_releases_the_outstanding_target(monkeypatch, tmp_path, source):
    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + [1, 0, 0, 0, 0, 0], 0.08, source, clock(), 2))
    servo_ticks(servo, clock, 55)
    assert servo.velocity[0] == servo.max_speed
    measured, grip = arm.read(), servo.gripper_command
    assert measured.joints_rad[0] < servo.command[0] and servo.velocity[0] > 0
    blocked = dataclasses.replace(measured, fault=JointBlock("J1 stall_status"))
    monkeypatch.setattr(arm, "read", lambda: blocked)
    servo_ticks(servo, clock, 1)
    monkeypatch.setattr(arm, "read", lambda: measured)
    servo_ticks(servo, clock, 10)
    for row in rows[-11:]:
        assert row["hold"] == "Arm hardware fault: J1 stall_status"
        np.testing.assert_array_equal(row["command_rad"], measured.joints_rad)
        assert not any(row["velocity_rad_s"])
        assert row["command_gripper_m"] == grip


@pytest.mark.parametrize("stale_first", [False, True])
def test_driver_block_uses_the_first_fresh_pose_once(monkeypatch, tmp_path, stale_first):
    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + 0.4, 0.08, "policy", clock(), 2))
    servo_ticks(servo, clock, 20)
    sample = arm.read()
    fault = JointBlock("J2 collision_status")
    if stale_first:
        stale = dataclasses.replace(sample, stamp_s=clock() - 1, joints_rad=home, fault=fault)
        monkeypatch.setattr(arm, "read", lambda: stale)
        servo_ticks(servo, clock, 1)
        assert servo.fault and np.all(servo.command > home)
    fresh = dataclasses.replace(sample, stamp_s=clock(), fault=None if stale_first else fault)
    monkeypatch.setattr(arm, "read", lambda: fresh)
    servo_ticks(servo, clock, 1)
    np.testing.assert_array_equal(servo.command, fresh.joints_rad)
    shifted = dataclasses.replace(fresh, stamp_s=clock(), joints_rad=fresh.joints_rad + 0.001)
    monkeypatch.setattr(arm, "read", lambda: shifted)
    servo_ticks(servo, clock, 1)
    np.testing.assert_array_equal(servo.command, fresh.joints_rad)
    assert rows[-1]["hold"] == "Arm hardware fault: J2 collision_status"


def test_servo_exit_brakes_to_rest_and_the_next_program_starts_at_the_measured_state(monkeypatch, tmp_path):
    """Leaving stops at rest and sends nothing more; the next start is at the measured joints and jaw opening, and
    stale feedback refuses a start."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + 0.5, 0.04, "teleop", clock(), 5.0))
    servo_ticks(servo, clock, 20)
    assert np.abs(servo.velocity).max() > 0
    servo.finish()
    assert not np.any(servo.velocity)
    sent = len(arm.sent)
    clock.sleep(1.0)
    assert len(arm.sent) == sent  # Nothing is sent after leaving.
    following = module.Servo(arm, rows.append, source="teleop", clock=clock, sleep=clock.sleep)
    following.start()
    np.testing.assert_allclose(following.command, arm.read().joints_rad)
    assert following.gripper_command == pytest.approx(arm.read().gripper_m)
    following.step()
    assert rows[-1]["command_gripper_force_n"] == module.load("robot")["limits"]["gripper_force_n"]
    stale = arm.read()
    monkeypatch.setattr(arm, "read", lambda: stale)
    clock.sleep(following.feedback_max_age_s + 0.1)
    with pytest.raises(RuntimeError, match="stale"):
        module.Servo(arm, rows.append, source="teleop", clock=clock, sleep=clock.sleep).start()


def test_control_starts_a_motion_within_its_start_tolerance_and_names_a_drifted_start(monkeypatch, tmp_path):
    """A motion starts while the measured joints are within the start tolerance the program gives; farther
    the caller gets StartDrifted. Other refusals raise ActionRejected."""
    from src.robot import control
    from src.robot.arm import Action, ActionRejected

    servo = servo_on_mock(monkeypatch, tmp_path)[1]
    ctl = control.Control(servo)
    positions = np.array([servo.command, servo.command + 0.001])

    def execute(offset_deg, tolerance_deg):
        ctl.stop()
        measured = servo.command + np.radians([offset_deg, 0.0, 0.0, 0.0, 0.0, 0.0])
        servo.feedback = dataclasses.replace(servo.feedback, joints_rad=measured)
        action = Action(positions, None, "program", 0.0, 0.1, period_s=servo.period_s, planned=True)
        return ctl.handle(dict(kind="act", id=1, action=action, start_tolerance_rad=np.radians(tolerance_deg)))

    assert execute(0.7, 1.0) is None and ctl.trajectory is not None
    reason = ctl.handle(dict(kind="act", id=2, action=waypoint(None, 0.03, "program", 0.0, 0.1)))
    assert reason == "A planned motion is running"
    assert execute(0.7, 0.5) == control.START_REFUSAL and ctl.trajectory is None
    link = control.ArmLink(control.ControlSpec(MockArm, "program", None, True))
    for refusal, error in ((control.START_REFUSAL, control.StartDrifted), ("The servo holds a fault", ActionRejected)):
        link.connection = S(send=lambda message, refusal=refusal: link.replies.__setitem__(message["id"], refusal))
        with pytest.raises(ValueError) as raised:
            link.request("act")
        assert type(raised.value) is error

    def last_tick(message):
        link.replies[message["id"]] = None
        link.stopped = "closed"

    link.connection = S(send=last_tick)
    assert link.request("stop") == 3 and not link.replies
    with pytest.raises(ValueError, match="closed"):
        link.request("resume")


def test_servo_can_interface_has_one_writer(monkeypatch, tmp_path):
    """A second claim of the same CAN interface is refused while the first is held."""
    from src.robot import can_link as module

    monkeypatch.setattr(module, "RUNTIME_DIR", tmp_path)
    first = module.claim_can("can9")
    with pytest.raises(RuntimeError, match="Another program"):
        module.claim_can("can9")
    module.claim_can("can8").close()
    first.close()
    module.claim_can("can9").close()


# ---- Calibrated kinematics, the vendor SDK boundary and Quest teleoperation decisions; no device. ----


def tcp_kinematics(joint_positions_rad) -> tuple[np.ndarray, np.ndarray]:
    """Return TCP transform and linear Jacobian (3x6, metres/radian) from raw encoder radians.

    URDF joint origins and the configured origin offsets define the same chain as src.robot.ik. This
    computation needs no simulator; offsets change the model, never the encoder record.
    """
    import xml.etree.ElementTree as ET
    from src.robot.model import load_calibration
    from src.utils.paths import URDF_PATH

    joints = np.asarray(joint_positions_rad, dtype=float)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("A taught pose needs six finite raw joint angles in radians")
    transform = np.eye(4)
    axes, origins = [], []
    offsets = load_calibration()["applied_offsets_rad"]
    root = ET.parse(URDF_PATH).getroot()
    for name, angle, offset in zip(JOINTS, joints, offsets):
        joint = root.find(f"joint[@name='{name}']")
        pose = joint.find("origin")
        origin = np.eye(4)
        origin[:3, 3] = np.fromstring(pose.get("xyz"), sep=" ")
        origin[:3, :3] = Rotation.from_euler("xyz", np.fromstring(pose.get("rpy"), sep=" ")).as_matrix()
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        axis /= np.linalg.norm(axis)
        transform = transform @ origin
        axes.append(transform[:3, :3] @ axis)
        origins.append(transform[:3, 3].copy())
        rotation = np.eye(4)
        rotation[:3, :3] = Rotation.from_rotvec(axis * (angle + offset)).as_matrix()
        transform = transform @ rotation
    tcp = load("robot")["tcp_offset"]
    tool = np.eye(4)
    tool[:3, 3] = tcp[:3]
    tool[:3, :3] = Rotation.from_euler("xyz", tcp[3:6]).as_matrix()
    transform = transform @ tool
    jacobian = np.cross(axes, transform[:3, 3] - np.asarray(origins)).T
    return transform, jacobian


def test_ik_chain_matches_the_calibrated_model_and_solves_reachable_poses():
    """The streamed-target chain is the station's calibrated TCP model and its IK returns to a reachable pose."""
    from src.robot.ik import Chain

    chain = Chain.station()
    rng = np.random.default_rng(3)
    for _ in range(5):
        joints = rng.uniform(chain.lower * 0.6, chain.upper * 0.6)
        transform, jacobian = chain.fk_jacobian(joints)
        reference, linear = tcp_kinematics(joints)
        np.testing.assert_allclose(transform, reference, atol=1e-12)
        np.testing.assert_allclose(jacobian[:3], linear, atol=1e-12)
        step = 1e-6
        for index in range(6):
            moved = chain.fk(joints + step * np.eye(6)[index])
            np.testing.assert_allclose((moved[:3, 3] - transform[:3, 3]) / step, jacobian[:3, index], atol=1e-5)
            spin = Rotation.from_matrix(moved[:3, :3] @ transform[:3, :3].T).as_rotvec() / step
            np.testing.assert_allclose(spin, jacobian[3:, index], atol=1e-5)
        seed = np.clip(joints + rng.normal(0, 0.05, 6), chain.lower, chain.upper)
        result = chain.solve(transform, seed, rotation_weight=0.5, max_evaluations=40)
        reached = chain.fk(result.x)
        assert np.linalg.norm(reached[:3, 3] - transform[:3, 3]) < 1e-4
        assert Rotation.from_matrix(reached[:3, :3] @ transform[:3, :3].T).magnitude() < 1e-3
        assert np.all(result.x >= chain.lower) and np.all(result.x <= chain.upper)
    with pytest.raises(TimeoutError):
        chain.solve(transform, seed, rotation_weight=0.5, max_evaluations=40, deadline_s=time.perf_counter())


def test_agx_arm_enables_in_can_mode_and_passes_si_commands_and_feedback(monkeypatch, tmp_path):
    """The SDK boundary leaves ended drag teaching, refuses active teaching, streams SI units, stamps feedback."""
    import sys

    from src.robot import can_link

    monkeypatch.setattr(can_link, "RUNTIME_DIR", tmp_path)
    calls = []
    stamp = time.time() - 0.01
    message = lambda **fields: S(timestamp=stamp, msg=S(**fields))  # noqa: E731
    flags = ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
             "collision_status", "driver_error_status", "stall_status", "sensor_status", "homing_status")
    raised: dict = {}  # Status bits set by the check: part ("gripper" or a joint number) -> bit names.
    def status(part):
        return S(driver_enable_status=part not in raised.get("disabled", ()),
                 **{name: name in raised.get(part, ()) for name in flags})

    class Gripper:
        def get_gripper_status(self):
            return message(value=-0.04, force=0.3, foc_status=status("gripper"))

        def move_gripper_m(self, value, force):
            calls.append(("gripper", value, force))

    class Arm:
        OPTIONS = S(EFFECTOR=S(AGX_GRIPPER="agx_gripper"))
        mode = 1
        enabled_after = 2

        def connect(self):
            calls.append("connect")

        def init_effector(self, name):
            return Gripper()

        teach_status = 0

        def get_arm_status(self):
            return message(ctrl_mode=self.mode, teach_status=self.teach_status)

        def enable(self):
            self.enabled_after -= 1
            calls.append("enable")
            return self.enabled_after <= 0

        def set_speed_percent(self, percent):
            calls.append(("speed", percent))

        def set_motion_mode(self, mode):
            calls.append(("mode", mode))
            if self.teach_status == 2:  # The control-mode frame ends the teaching mode the firmware reports.
                self.mode = 1

        def get_joint_angles(self):
            return S(timestamp=stamp, msg=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

        def get_motor_states(self, index):
            return message(velocity=0.01 * index, torque=0.1 * index)

        def get_driver_states(self, index):
            return message(foc_status=status(index))

        def move_j(self, joints):
            calls.append(("j", joints))

    arm_instance = Arm()
    monkeypatch.setitem(sys.modules, "pyAgxArm", S(AgxArmFactory=S(create_arm=lambda config: arm_instance),
                                                    create_agx_arm_config=lambda **kwargs: kwargs))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    from src.robot.agx_arm import AgxArm

    settings = load("robot")["driver"]
    arm = AgxArm("can7")
    assert calls == ["connect", "enable", "enable", ("speed", settings["speed_percent"]),
                     ("mode", "j")]
    state = arm.read()
    np.testing.assert_allclose(state.joints_rad, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert state.gripper_m == pytest.approx(0.04) and state.gripper_force_n == pytest.approx(0.3)
    np.testing.assert_allclose(state.efforts_nm, 0.1 * np.arange(1, 7))
    assert 0 <= time.monotonic() - state.stamp_s < 1.0
    assert state.fault is None
    # Driver and gripper faults are reported; the gripper's sensor and zeroing bits are not faults.
    raised.update({3: ("driver_overcurrent",), "gripper": ("motor_overheating", "sensor_status", "homing_status"),
                   "disabled": (5,)})
    assert arm.read().fault == "J3 driver_overcurrent, J5 driver disabled, gripper motor_overheating"
    assert not isinstance(arm.read().fault, JointBlock)
    raised.clear()
    for bit in ("stall_status", "collision_status"):
        raised[1] = (bit,)
        state = arm.read()
        assert isinstance(state.fault, JointBlock) and state.fault == f"J1 {bit}"
    raised.clear()
    arm.send(np.array([0.1] * 6), 0.05, 0.35)
    assert calls[-2:] == [("j", [0.1] * 6), ("gripper", 0.05, 0.35)]
    with pytest.raises(RuntimeError, match="Another program"):
        AgxArm("can7")
    arm.writer_lock.close()
    # Drag teaching still recording: refused without a command.
    arm_instance.mode, arm_instance.teach_status = 2, 1
    calls.clear()
    with pytest.raises(RuntimeError, match="drag teaching"):
        AgxArm("can7")
    assert calls == ["connect"]
    # Drag teaching ended on the arm: the control-mode frame goes out at speed 0 before the motors are enabled.
    arm_instance.mode, arm_instance.teach_status, arm_instance.enabled_after = 2, 2, 1
    calls.clear()
    switched = AgxArm("can7")
    assert calls == ["connect", ("speed", 0), ("mode", "j"), "enable", ("speed", settings["speed_percent"]),
                     ("mode", "j")]
    switched.writer_lock.close()


def test_can_link_counts_sockets_of_other_programs_and_the_real_arm_refuses_them(monkeypatch, tmp_path):
    """An open CAN socket of another program, also a silent one, is counted and stops the real-arm start."""
    import sys

    from src.robot import can_link

    proc = tmp_path / "proc"
    proc.mkdir()
    header = "\nreceive list 'rx_all':\n  device   can_id   can_mask  function  userdata   matches  ident\n"
    (proc / "rcvlist_all").write_text(
        header + "   can0      000    00000000  0000000000000000  0000000000000000  115569666  raw\n")
    (proc / "rcvlist_fil").write_text("\nreceive list 'rx_fil':\n  (can0: no entry)\n  (can1: no entry)\n")
    assert can_link.attached_sockets("can0", proc) == 1 and can_link.attached_sockets("can1", proc) == 0
    can_link.require_exclusive("can1", proc)
    with pytest.raises(RuntimeError, match="attached to can0"):
        can_link.require_exclusive("can0", proc)
    # The real-arm wrapper refuses before it connects or commands anything.
    connected = []
    monkeypatch.setattr(can_link, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(can_link, "PROC_CAN", proc)
    monkeypatch.setitem(sys.modules, "pyAgxArm", S(
        AgxArmFactory=S(create_arm=lambda config: connected.append(config)),
        create_agx_arm_config=lambda **kwargs: kwargs))
    from src.robot.agx_arm import AgxArm

    with pytest.raises(RuntimeError, match="attached to can0"):
        AgxArm("can0")
    assert not connected


def test_arm_check_measures_the_lag_of_a_simulated_arm_and_refuses_before_moving(monkeypatch, tmp_path):
    """The step check reports the follower's lag and returns to the start; refusals command nothing."""
    from src.robot import arm_check

    arm_check.main(["step", "--arm", "mock", "--joint", "1", "--delta-deg", "8", "--speed-deg-s", "20",
                    "--output", str(tmp_path / "step")])
    report = json.loads((tmp_path / "step/report.json").read_text())
    rows = (tmp_path / "step/rows.jsonl").read_text().splitlines()
    # The simulated arm follows with a 0.1 s first-order lag.
    assert 0.08 <= report["lag_s"] <= 0.13 and report["end_error_deg"] < 0.1, report
    assert len(rows) == report["ticks"] and {json.loads(row)["source"] for row in rows} == {"check"}
    first, last = json.loads(rows[0]), json.loads(rows[-1])
    np.testing.assert_allclose(last["command_rad"], first["measured_rad"], atol=1e-9)
    servo, moved = arm_check.open_servo("mock")
    with pytest.raises(ValueError, match="limits"):
        arm_check.step(servo, moved, 4, float(np.deg2rad(170.0)), float(np.deg2rad(10.0)))
    with pytest.raises(ValueError, match="speed"):
        arm_check.step(servo, moved, 1, float(np.deg2rad(5.0)), 2 * servo.max_speed)
    assert not moved
    # The real arm is not opened without the operator's confirmation.
    monkeypatch.setattr(arm_check, "open_servo", lambda kind: pytest.fail("the arm was opened"))
    with pytest.raises(SystemExit):
        arm_check.main(["hold", "--arm", "real"])


def quest_teleop():
    """Return the D-R2 controller on the station chain with a reachable current command."""
    from src.robot.ik import Chain
    from src.teleop.quest import QuestTeleop

    settings = copy.deepcopy(load("teleop"))
    settings["ik"]["time_budget_s"] = 5.0  # The wall-clock solver budget must not decide a check on a busy host.
    chain = Chain.station()
    teleop = QuestTeleop(settings, chain, 0.02, np.deg2rad(45.), np.deg2rad(180.))
    return teleop, teleop.home_joints.copy(), settings


def quest_hand(position=(0.2, 1.1, -0.3), rotation=None, trigger=0.0, squeeze=False, **buttons):
    """Return one tracked controller in WebXR coordinates."""
    from src.teleop.vr_server import ControllerState

    quaternion = Rotation.identity() if rotation is None else rotation
    return ControllerState(np.array(position, float), quaternion.as_quat(), trigger, squeeze, dict(buttons))


def test_leader_pose_is_smoothed_restarts_after_a_pause_and_stops_at_the_joint_limits():
    """The filter reaches 63 % of a step after its time constant; a joint at a URDF limit is a place to stop."""
    from src.teleop.leader import LeaderArm

    limits = np.tile([-1.0, 1.0], (6, 1))
    state = dict(fresh=True, joint_velocities_rad_s=[0.5] * 6)
    leader = LeaderArm(lambda: state, limits, 0.1)
    leader.smoothing_s, leader.velocity_gain = 0.1, 1.0

    def at(now_s, pose):
        """Return the leader's action for one pose of all joints."""
        state["joint_positions_rad"] = np.full(6, pose) - leader.offset_rad
        return leader.act({}, now_s)

    np.testing.assert_allclose(at(0.0, 0.2).joints_rad[0], 0.2)
    for tick in range(1, 21):
        action = at(0.005 * tick, 0.6)
    np.testing.assert_allclose(action.joints_rad[0], 0.2 + 0.4 * (1 - np.exp(-1)))
    np.testing.assert_allclose(action.velocity_rad_s, 0.5)
    assert action.gripper_m is None
    np.testing.assert_allclose(at(5.0, -0.3).joints_rad[0], -0.3)
    limited = at(10.0, 3.0)
    np.testing.assert_allclose(limited.joints_rad[0], 1.0)
    assert not np.any(limited.velocity_rad_s)
    leader.smoothing_s = 0
    np.testing.assert_allclose(at(10.005, 0.1).joints_rad[0], 0.1)


def test_quest_teleop_follows_only_after_alignment_and_maps_hand_motion_to_the_robot_frame():
    """Left X aligns the heading; then a held grip moves the TCP by the scaled hand motion in robot axes."""
    teleop, joints, settings = quest_teleop()
    left = quest_hand((-0.2, 1.1, -0.3))
    step = teleop.step(joints, 0.1, joints, left, quest_hand(squeeze=True), None, 0.02)
    assert step.joints_rad is None and step.freeze and not step.deadman  # Not aligned: no following.
    teleop.step(joints, 0.1, joints, left, quest_hand(), None, 0.02)
    heading = Rotation.from_euler("y", 35, degrees=True)  # The operator faces 35 degrees off WebXR -Z.
    step = teleop.step(joints, 0.1, joints, quest_hand((-0.2, 1.1, -0.3), x=True), quest_hand(), heading.as_quat(), 0.02)
    assert teleop.frame_calibrated and "left_x" in step.events
    teleop.step(joints, 0.1, joints, left, quest_hand(), None, 0.02)
    start = teleop.chain.fk(joints)
    forward = heading.apply([0., 0., -1.])  # Headset forward is robot +X.
    origin = np.array([0.2, 1.1, -0.3])
    command = joints.copy()
    for tick in range(150):
        hand = origin + forward * min(0.05, 0.002 * tick)
        step = teleop.step(command, 0.1, command, left, quest_hand(hand, squeeze=True), None, 0.02)
        assert step.deadman and step.ik_ok and not step.freeze
        command = step.joints_rad
    moved = teleop.chain.fk(command)[:3, 3] - start[:3, 3]
    np.testing.assert_allclose(moved, [0.05 * settings["mapping"]["scale"], 0., 0.], atol=2e-3)
    # Releasing the grip holds the joints where the command is.
    step = teleop.step(command, 0.1, command, left, quest_hand(hand), None, 0.02)
    assert step.joints_rad is None and step.freeze and not step.deadman


def test_quest_teleop_holds_on_lost_tracking_and_resumes_without_the_lost_displacement():
    """A missing right controller holds; when tracking returns the held grip continues from the current pose."""
    teleop, joints, _ = quest_teleop()
    left = quest_hand((-0.2, 1.1, -0.3))
    teleop.step(joints, 0.1, joints, quest_hand((-0.2, 1.1, -0.3), x=True), quest_hand(),
                Rotation.identity().as_quat(), 0.02)
    teleop.step(joints, 0.1, joints, left, quest_hand(), None, 0.02)
    command = joints.copy()
    for tick in range(20):
        step = teleop.step(command, 0.1, command, left, quest_hand((0.2, 1.1, -0.3 - 0.001 * tick), squeeze=True),
                           None, 0.02)
        command = step.joints_rad
    lost = teleop.step(command, 0.1, command, None, None, None, 0.02)
    assert lost.joints_rad is None and lost.freeze and not lost.tracking and teleop.needs_release
    far = quest_hand((0.5, 1.4, -0.9), squeeze=True)  # The hand moved a long way while untracked.
    back = teleop.step(command, 0.1, command, left, far, None, 0.02)
    assert back.joints_rad is None and back.freeze and not teleop.needs_release
    follow = teleop.step(command, 0.1, command, left, far, None, 0.02)
    assert follow.deadman and follow.joints_rad is not None
    np.testing.assert_allclose(follow.joints_rad, command, atol=1e-6)


def test_quest_held_buttons_do_not_toggle_recording_or_grip_again_after_left_tracking_drops():
    teleop, joints, _ = quest_teleop()
    pressed = quest_hand(thumbstick=True, squeeze=True)

    def tick(left):
        step = teleop.step(joints, 0.1, joints, left, quest_hand(), Rotation.identity().as_quat(), 0.02)
        return step.events, teleop.gripper_hold

    assert tick(quest_hand(x=True, thumbstick=True)) == ({"left_x"}, False)
    tick(quest_hand())
    assert tick(pressed) == ({"left_grip"}, True)
    assert tick(None) == (set(), True)
    assert tick(pressed) == (set(), True)
    tick(quest_hand())
    assert tick(pressed) == ({"left_grip"}, False)


def test_quest_teleop_buttons_gripper_and_homing():
    """A/B and Y stay local, left grip reaches the program, the trigger closes progressively, Y homes at its own speed
    and B or a silent headset cancels it."""
    teleop, home, settings = quest_teleop()
    joints = home - np.deg2rad([0., 20., 0., 0., 0., 0.])
    aligned = Rotation.identity().as_quat()
    teleop.step(joints, 0.1, joints, quest_hand((-0.2, 1.1, -0.3), x=True), quest_hand(), aligned, 0.02)
    left = quest_hand((-0.2, 1.1, -0.3))
    step = teleop.step(joints, 0.1, joints, quest_hand((-0.2, 1.1, -0.3), squeeze=True, y=True),
                       quest_hand(a=True), None, 0.02)
    assert step.events == {"left_grip"} and step.homing and teleop.homing
    lost = teleop.step(joints, 0.1, joints, None, None, None, 0.02)
    assert lost.events == {"home_cancelled"} and not teleop.homing
    held_y = quest_hand((-0.2, 1.1, -0.3), y=True)
    assert not teleop.step(joints, 0.1, joints, held_y, quest_hand(), None, 0.02).homing
    teleop.step(joints, 0.1, joints, left, quest_hand(), None, 0.02)
    vertical = teleop.step(joints, 0.1, joints, left, quest_hand(a=True), None, 0.02)
    assert not vertical.events and teleop.grasp.mode == "vertical"
    gripper = 0.1
    for _ in range(100):
        step = teleop.step(joints, gripper, joints, left, quest_hand(trigger=0.5), None, 0.02)
        speed = abs(step.gripper_m - gripper) / 0.02
        assert speed <= settings["gripper"]["close_speed_m_s"] + 1e-9
        gripper = step.gripper_m
    assert gripper == pytest.approx(0.05, abs=1e-3)  # Half trigger, half closure.
    teleop.start_home()
    teleop.step(joints, gripper, joints, left, quest_hand(), None, 0.02)
    cancelled = teleop.step(joints, gripper, joints, left, quest_hand(b=True), None, 0.02)
    assert cancelled.events == {"home_cancelled"} and cancelled.freeze and not teleop.homing
    assert teleop.grasp.mode != "parallel"  # The button that cancels does not also choose a grasp posture.
    teleop.step(joints, gripper, joints, left, quest_hand(), None, 0.02)
    teleop.start_home()
    assert teleop.step(joints, gripper, joints, left, quest_hand(), None, 0.02).homing
    silent = teleop.step(joints, gripper, joints, None, None, None, 0.02)  # The headset's data went stale.
    assert silent.events == {"home_cancelled"} and silent.joints_rad is None and not teleop.homing
    assert not teleop.step(joints, gripper, joints, left, quest_hand(), None, 0.02).homing  # Y starts it again.
    teleop.step(joints, gripper, joints, left, quest_hand(), None, 0.02)
    teleop.start_home()
    measured = joints.copy()
    limit = np.deg2rad(settings["home"]["max_joint_speed_deg_s"]) * 0.02
    previous = measured.copy()
    for _ in range(400):
        step = teleop.step(measured, gripper, measured, left, quest_hand(), None, 0.02)
        if step.home_reached:
            break
        assert step.homing and np.max(np.abs(step.joints_rad - previous)) <= limit + 1e-12
        previous = measured = step.joints_rad
    assert step.home_reached and not teleop.homing
    np.testing.assert_allclose(step.joints_rad, home)


def test_quest_homing_continues_at_its_own_speed_after_the_servo_held(monkeypatch, tmp_path):
    """The home target waits at the held command: after 1.0 or 1.5 s without feedback the arm does not chase it."""
    from src.teleop.quest import QuestPolicy

    peaks = []
    for stop_ticks in (0, 200, 300):
        _, servo, arm, clock, rows, _ = servo_on_mock(monkeypatch, tmp_path)
        teleop, home, settings = quest_teleop()
        arm.joints_rad = arm.command = home + np.deg2rad([80.0, 0, 0, 0, 0, 0])
        servo.start()
        policy = QuestPolicy(teleop, S(latest=lambda: (quest_hand(), quest_hand(), None, 0.0)))
        teleop.start_home()

        def decide_and_tick(count):
            for _ in range(count // 4):  # 50 Hz decisions, 200 Hz servo.
                servo.set_action(policy.act(rows[-1], clock()))
                servo_ticks(servo, clock, 4)

        servo_ticks(servo, clock, 1)
        decide_and_tick(60)
        if stop_ticks:
            read, last = arm.read, arm.read()
            arm.read = lambda: last
            decide_and_tick(stop_ticks)
            arm.read = read
            assert rows[-1]["hold"] == "stale feedback"
            lead = np.abs(np.subtract(rows[-1]["target_rad"], rows[-1]["command_rad"])).max()
            assert lead <= np.deg2rad(settings["home"]["max_joint_speed_deg_s"]) * policy.period_s + 1e-9
        decide_and_tick(600)
        assert policy.events.get_nowait() == "home_reached"
        np.testing.assert_allclose(servo.command, home, atol=np.deg2rad(settings["home"]["reached_tolerance_deg"]))
        peaks.append(np.abs(np.diff([row["command_rad"] for row in rows], axis=0)).max() / servo.period_s)
    np.testing.assert_allclose(peaks, peaks[0], rtol=1e-3)


@pytest.mark.parametrize("fault", ["untracked", "nan", "trigger", "quaternion"])
def test_quest_page_data_that_is_not_a_tracked_finite_pose_is_no_controller(fault):
    """Only a tracked controller with finite pose, unit quaternion and trigger in range drives the arm."""
    from src.teleop.vr_server import parse_controller

    data = dict(tracked=True, position=dict(x=0.1, y=1.0, z=-0.2), quaternion=dict(x=0, y=0, z=0, w=2),
                trigger=0.4, buttons=dict(squeeze=True, a=False))
    state = parse_controller(data)
    assert state is not None and state.squeeze and state.quaternion[3] == pytest.approx(1.0)
    if fault == "untracked":
        data["tracked"] = False
    elif fault == "nan":
        data["position"]["x"] = float("nan")
    elif fault == "trigger":
        data["trigger"] = 1.5
    else:
        data["quaternion"] = dict(x=0, y=0, z=0, w=0)
    assert parse_controller(data) is None


@pytest.fixture
def tight_table(monkeypatch):
    """Check table contacts with a 5 mm tolerance: the poses below are placed for it, and the station value in
    config/robot.yaml is tuned on the arm."""
    monkeypatch.setitem(load("robot")["protection"], "collision_tolerance_m", {"self": 0.005, "table": 0.005})


def pose_at(chain, home, position):
    """Return joints that keep the home orientation with the TCP at position (m)."""
    target = chain.fk(home)
    target[:3, 3] = position
    result = chain.solve(target, home, rotation_weight=0.5, max_evaluations=80)
    np.testing.assert_allclose(chain.fk(result.x)[:3, 3], position, atol=1e-3)
    return result.x


def test_collision_model_reports_the_table_and_nothing_in_free_poses(tight_table):
    """Free poses are clear; fingers below the tabletop are a collision."""
    from src.robot.model import CollisionModel
    from src.robot.ik import Chain

    chain = Chain.station()
    home = np.deg2rad(load("teleop")["home"]["joints_deg"])
    empty = CollisionModel()
    assert empty.penetration(home, 0.05) == (0.0, None)
    above = pose_at(chain, home, [0.35, 0.0, 0.05])
    below = pose_at(chain, home, [0.35, 0.0, -0.03])
    assert empty.penetration(above, 0.066) == (0.0, None)
    depth, parts = empty.penetration(below, 0.05)
    assert depth > 0.01 and "table" in parts


def test_collision_model_lets_the_closed_jaws_rest_against_each_other():
    """Fully closed jaws touch each other by design: no arm pose reports them as a collision."""
    from src.robot.model import CollisionModel

    home = np.deg2rad(load("teleop")["home"]["joints_deg"])
    model = CollisionModel()
    offsets_rad = np.random.default_rng(0).uniform(-0.6, 0.6, (300, 6))
    touching = [model.penetration(home + offset, 0.0)[1] for offset in offsets_rad]
    assert "gripper_link1 and gripper_link2" not in touching


def test_collision_model_finds_the_arm_against_itself_whatever_the_table_tolerance():
    """Links 2 cm into each other are a collision although table contacts that shallow are ignored."""
    from src.robot.model import CollisionModel

    # Clear of the base and the table, so that these two links are the deepest contact.
    model = CollisionModel()
    depth, parts = model.penetration(np.deg2rad([-15.3, 47.8, -3.0, 77.1, -62.0, 111.1]), 0.05)
    assert depth > 0.01 and parts == "link1 and link5"
    # Here the same two links touch as well, but link4 is far deeper in the base: the deepest contact is reported.
    depth, parts = model.penetration(np.deg2rad([-52.1, 170.0, -5.8, 87.6, -81.4, 78.4]), 0.05)
    contacts = model.data.contact[: model.data.ncon]
    assert ("link1", "link5") in {(model.parts[contact.geom1], model.parts[contact.geom2]) for contact in contacts}
    assert depth > 0.05 and parts == "base_link and link4"


# The hand folded back into the base; the straight joint path from home to it touches nothing else.
IN_THE_BASE_RAD = np.deg2rad([92.6, 121.4, -8.9, 64.7, -69.3, 46.3])


def test_collision_model_finds_the_arm_against_its_base_but_not_the_joint_it_turns_on():
    """The hand in the base is a collision; link1, which sits on the base, is none at any joint1 angle."""
    from src.robot.model import CollisionModel, joint_position_limits

    model = CollisionModel()
    depth, parts = model.penetration(IN_THE_BASE_RAD, 0.05)
    assert depth > 0.01 and "base_link" in parts
    home = np.deg2rad(load("teleop")["home"]["joints_deg"])
    for yaw in np.linspace(*joint_position_limits()[0], 60):
        assert model.penetration(np.r_[yaw, home[1:]], 0.05) == (0.0, None)


def test_planner_and_servo_keep_the_arm_out_of_its_base(monkeypatch, tmp_path):
    """A path into the base is refused, a streamed target in it is not followed, and the arm can move back home."""
    from src.robot.arm import ActionRejected
    from src.robot.ik import Chain
    from src.robot.model import CollisionModel
    from src.robot.planner import Planner

    module, servo, arm, clock, rows, _ = servo_on_mock(monkeypatch, tmp_path)
    home = np.deg2rad(load("teleop")["home"]["joints_deg"])
    with pytest.raises(ActionRejected, match="base_link"):
        Planner(Chain.station()).plan_joints(home, IN_THE_BASE_RAD, "free", 0.05)
    arm.joints_rad, arm.command = home.copy(), home.copy()
    servo.start()
    collision = CollisionModel()
    servo.watch_collisions(collision)
    path = np.linspace(home, IN_THE_BASE_RAD, 400)
    for target in [*path, *path[-1:].repeat(100, axis=0)]:
        servo.set_action(waypoint(target, 0.05, "policy", clock(), 1.0))
        servo_ticks(servo, clock, 1)
    assert rows[-1]["hold"].startswith("collision: ") and "base_link" in rows[-1]["hold"]
    assert collision.penetration(servo.command, servo.gripper_command)[0] == 0.0
    for _ in range(600):
        servo.set_action(waypoint(home, 0.05, "policy", clock(), 1.0))
        servo_ticks(servo, clock, 1)
    assert rows[-1]["hold"] is None
    np.testing.assert_allclose(servo.command, home, atol=1e-9)


def test_servo_stops_short_of_a_collision_and_can_move_back_out(monkeypatch, tmp_path):
    """A target under the table is not followed into the table; a target back above it is followed again."""
    from src.robot.model import CollisionModel
    from src.robot.ik import Chain

    module, servo, arm, clock, rows, _ = servo_on_mock(monkeypatch, tmp_path)
    chain = Chain.station()
    home = np.deg2rad(load("teleop")["home"]["joints_deg"])
    above, below = pose_at(chain, home, [0.35, 0.0, 0.06]), pose_at(chain, home, [0.35, 0.0, -0.04])
    arm.joints_rad, arm.command = above.copy(), above.copy()
    servo.start()
    collision = CollisionModel()
    servo.watch_collisions(collision)
    for _ in range(300):
        servo.set_action(waypoint(below, 0.05, "program", clock(), 1.0))
        servo_ticks(servo, clock, 1)
    assert rows[-1]["hold"].startswith("collision: ") and "table" in rows[-1]["hold"]
    assert collision.penetration(servo.command, servo.gripper_command)[0] == 0.0
    assert chain.fk(servo.command)[2, 3] < 0.06 and not np.any(servo.velocity)
    for _ in range(300):
        servo.set_action(waypoint(above, 0.05, "program", clock(), 1.0))
        servo_ticks(servo, clock, 1)
    assert rows[-1]["hold"] is None
    np.testing.assert_allclose(servo.command, above, atol=1e-9)


# ---- Step motions on the servo (src.robot.motion) with the simulated arm; real time, no CAN. ----


def recorded_commands(path, first):
    """Read every command since the start of a move, with no gap in the telemetry window."""
    rows = [row for row in read_servo_rows(path, 5.0, None) if row["sequence"] >= first]
    assert [row["sequence"] for row in rows] == list(range(first, rows[-1]["sequence"] + 1))
    return np.array([row["command"]["joint_positions_rad"] for row in rows])


class FailingArm(MockArm):
    """A simulated arm whose sends fail from fail_after_s on, as on a lost CAN link."""

    def __init__(self, joints_rad, gripper_m, fail_after_s: float):
        super().__init__(joints_rad, gripper_m, lag_s=0.03)
        self.fail_at = self.clock() + fail_after_s

    def send(self, joints_rad, gripper_m, gripper_force_n):
        """Accept the command until the failure time, then raise."""
        if self.clock() > self.fail_at:
            raise RuntimeError("CAN send failed")
        super().send(joints_rad, gripper_m, gripper_force_n)


class DisabledGripperArm(MockArm):
    """A simulated arm whose gripper reports itself disabled."""

    def read(self):
        """Return the simulated feedback with the gripper disabled."""

        return dataclasses.replace(super().read(), gripper_enabled=False)


# A pose in the middle of the workspace with room to move in every direction, joint radians (the READY pose
# taught on the station on 2026-11-17).
READY_JOINTS_RAD = np.array([0.00031415926535897936, 0.6235014219824544, -1.1668224181282891,
                             0.8314399490650587, 0.02727949620867137, 0.007051130178057092])


def start_motion(arm, telemetry_path=None):
    """Start an ArmMotion whose control process builds the simulated arm of the factory arm."""
    from src.robot.control import ControlSpec
    from src.robot.ik import Chain
    from src.robot.motion import ArmMotion
    from src.robot.planner import Planner

    motion = ArmMotion(ControlSpec(arm, "program", telemetry_path, True), Planner(Chain.station()))
    motion.start()
    return motion


@pytest.fixture(scope="module")
def motion_rig(tmp_path_factory):
    """Start one ArmMotion control process on a simulated arm at the READY pose."""
    home = READY_JOINTS_RAD
    telemetry = tmp_path_factory.mktemp("servo") / "servo.ring"
    motion = start_motion(functools.partial(MockArm, home, 0.05, lag_s=0.03), telemetry)
    time.sleep(0.1)
    yield S(motion=motion, chain=motion.planner.chain, home=home, telemetry=telemetry)
    motion.close()


def motion_step(name, position, quaternion, planner, profile="object", blend_radius_m=0.0):
    """Return one arm step in the planner's step form."""
    return dict(kind="arm", name=name, planner=planner, profile=profile, blend_radius_m=blend_radius_m,
                target=dict(position_m=list(position), quaternion_xyzw=list(quaternion)))


def test_motion_plans_stay_inside_profile_limits_and_lines_are_straight(motion_rig):
    """A PTP and a LIN step end at their target; samples respect the profile and the line stays straight."""
    rig = motion_rig
    start = rig.motion.status()["joint_positions_rad"]
    pose = rig.motion.planner.fk(start)
    origin, quaternion = np.array(pose["position_m"]), pose["quaternion_xyzw"]
    raised, side = origin + [0.0, 0.0, 0.06], origin + [0.0, 0.10, 0.06]
    plan = rig.motion.planner.plan(start, [motion_step("Raise", raised, quaternion, "PTP", "free"),
                                   motion_step("Slide", side, quaternion, "LIN")], 0.05)
    positions, period = plan["positions"], rig.motion.period_s
    np.testing.assert_allclose(positions[0], start)
    np.testing.assert_allclose(rig.chain.fk(positions[-1])[:3, 3], side, atol=1e-3)
    velocity = np.diff(positions, axis=0) / period
    limits = load("robot")["limits"]
    assert np.abs(velocity).max() <= np.deg2rad(limits["max_joint_speed_deg_s"]) * 1.02
    assert np.abs(np.diff(velocity, axis=0)).max() / period <= np.deg2rad(limits["max_joint_acceleration_deg_s2"]) * 1.2
    tcp = np.array([rig.chain.fk(joints)[:3, 3] for joints in positions])
    line = tcp[np.linalg.norm(tcp - raised, axis=1).argmin():]
    assert np.abs(line[:, 0] - raised[0]).max() < 1e-3 and np.abs(line[:, 2] - raised[2]).max() < 1e-3
    speed = np.linalg.norm(np.diff(line, axis=0), axis=1) / period
    assert speed.max() <= limits["max_tcp_speed_m_s"] * load("robot")["motion"]["profiles"]["object"]["tcp"][0] * 1.05
    assert np.allclose(velocity[0], 0, atol=0.05) and np.allclose(velocity[-1], 0, atol=0.05)
    with pytest.raises(ValueError, match="reach"):
        rig.motion.planner.plan(start, [motion_step("Too far", origin + [0.6, 0.0, 0.3], quaternion, "LIN")], 0.05)
    down = np.deg2rad(load("teleop")["home"]["joints_deg"])  # Gripper pointing down, close to the base.
    above = pose_at(rig.chain, down, [0.35, 0.0, 0.10])
    pointing_down = rig.motion.planner.fk(above)["quaternion_xyzw"]
    with pytest.raises(ValueError, match="collides"):
        rig.motion.planner.plan(above, [motion_step("Into the table", [0.35, 0.0, -0.04], pointing_down, "LIN")], 0.05)


def test_motion_blend_passes_a_target_inside_its_radius_without_stopping_and_keeps_the_limits(motion_rig):
    """A blended target is passed in motion within its radius and inside the station limits; a reversal stops."""
    rig = motion_rig
    start = rig.motion.status()["joint_positions_rad"]
    pose = rig.motion.planner.fk(start)
    origin, quaternion = np.array(pose["position_m"]), pose["quaternion_xyzw"]
    limits, period = load("robot")["limits"], rig.motion.period_s
    radius = limits["max_blend_radius_m"]
    joint, cartesian = (load("robot")["motion"]["profiles"]["object"][space] for space in ("joint", "tcp"))

    def corner(points, blend_radius_m) -> tuple[dict, np.ndarray]:
        """Return the plan of straight lines through the points and its TCP positions."""
        steps = [motion_step(f"Line {index}", point, quaternion, "LIN", blend_radius_m=blend_radius_m)
                 for index, point in enumerate(points)]
        plan = rig.motion.planner.plan(start, steps, 0.05)
        return plan, np.array([rig.chain.fk(joints)[:3, 3] for joints in plan["positions"]])

    raised, side = origin + [0.0, 0.0, 0.06], origin + [0.0, 0.10, 0.06]
    stopped, _ = corner([raised, side], 0.0)
    blended, tcp = corner([raised, side], radius)
    assert blended["duration_s"] < stopped["duration_s"] - 5 * period
    np.testing.assert_allclose(blended["positions"][-1], stopped["positions"][-1], atol=1e-9)
    distance = np.linalg.norm(tcp - raised, axis=1)
    nearest = int(distance.argmin())
    assert 0.0 < distance[nearest] <= radius
    # Rest to rest the TCP stands at the target; blended it keeps moving there.
    assert np.linalg.norm(tcp[nearest + 1] - tcp[nearest - 1]) / (2 * period) > 0.01
    # Outside the radius the two lines are unchanged.
    outside = distance > radius
    before, after = outside & (np.arange(len(tcp)) < nearest), outside & (np.arange(len(tcp)) > nearest)
    assert np.abs(tcp[before][:, :2] - origin[:2]).max() < 1e-3
    assert np.abs(tcp[after][:, [0, 2]] - raised[[0, 2]]).max() < 1e-3
    velocity = np.diff(blended["positions"], axis=0) / period
    assert np.abs(velocity).max() <= np.deg2rad(limits["max_joint_speed_deg_s"]) * joint[0] * 1.01
    assert (np.abs(np.diff(velocity, axis=0)).max() / period
            <= np.deg2rad(limits["max_joint_acceleration_deg_s2"]) * joint[1] * 1.01)
    tcp_velocity = np.diff(tcp, axis=0) / period
    assert np.linalg.norm(tcp_velocity, axis=1).max() <= limits["max_tcp_speed_m_s"] * cartesian[0] * 1.01
    assert (np.linalg.norm(np.diff(tcp_velocity, axis=0), axis=1).max() / period
            <= limits["max_tcp_acceleration_m_s2"] * cartesian[1] * 1.01)
    # A sharper corner whose two motions add beyond the acceleration limit is timed more gently and
    # still passed in motion, inside the same limits.
    forward, across = origin + [0.06, 0.0, 0.0], origin + [0.06, 0.10, 0.0]
    gentle, gentle_tcp = corner([forward, across], radius)
    assert gentle["duration_s"] < corner([forward, across], 0.0)[0]["duration_s"] - 2 * period
    assert 0.0 < np.linalg.norm(gentle_tcp - forward, axis=1).min() <= radius
    gentle_velocity = np.diff(gentle["positions"], axis=0) / period
    assert (np.abs(np.diff(gentle_velocity, axis=0)).max() / period
            <= np.deg2rad(limits["max_joint_acceleration_deg_s2"]) * joint[1] * 1.01)
    gentle_tcp_velocity = np.diff(gentle_tcp, axis=0) / period
    assert (np.linalg.norm(np.diff(gentle_tcp_velocity, axis=0), axis=1).max() / period
            <= limits["max_tcp_acceleration_m_s2"] * cartesian[1] * 1.01)
    # Reversing at the target needs the full stop: the plan is the rest-to-rest one.
    lowered = origin + [0.0, 0.0, -0.05]
    np.testing.assert_allclose(corner([lowered, origin], radius)[0]["positions"],
                               corner([lowered, origin], 0.0)[0]["positions"])
    with pytest.raises(ValueError, match="blend radius"):
        corner([raised, side], radius * 1.5)


def test_motion_runs_a_plan_to_measured_arrival_and_stops_on_interruption(motion_rig):
    """A plan reaches its end on the measured joints; Stop brakes it to rest on its path within the servo limit."""
    rig = motion_rig
    start = rig.motion.status()["joint_positions_rad"]
    pose = rig.motion.planner.fk(start)
    target = np.array(pose["position_m"]) + [0.0, -0.08, 0.04]
    plan = rig.motion.planner.plan(start, [motion_step("Move", target, pose["quaternion_xyzw"], "LIN")], 0.05)
    rig.motion.execute(plan, lambda: False)
    state = rig.motion.status()
    np.testing.assert_allclose(state["joint_positions_rad"], plan["end_rad"], atol=1e-9)
    assert np.max(np.abs(np.array(state["measured_joint_positions_rad"]) - plan["end_rad"])) <= rig.motion.planner.position_tolerance
    # The control process publishes its rows for the recorder with the program's source.
    published = read_servo_rows(rig.telemetry, 5.0, None)
    assert {row["command"]["source"] for row in published[-20:]} == {"program"}
    with pytest.raises(ValueError, match="changed since"):
        rig.motion.execute(plan, lambda: False)  # The arm is no longer at the start of this plan.
    back = rig.motion.planner.plan(plan["end_rad"], [motion_step("Back", pose["position_m"], pose["quaternion_xyzw"], "PTP")],
                           0.05)
    first = read_servo_rows(rig.telemetry, 5.0, None, latest=True)[0]["sequence"]
    begun = time.monotonic()
    rig.motion.execute(back, lambda: time.monotonic() - begun > 0.3)
    # Execute returns with the command at rest, short of the end, on the planned path.
    stopped = rig.motion.status()
    assert not np.any(rig.motion.row["velocity_rad_s"])
    assert not np.allclose(stopped["joint_positions_rad"], back["end_rad"], atol=1e-3)
    commands = recorded_commands(rig.telemetry, first)
    path = back["positions"]
    for command in commands[np.flatnonzero(np.any(np.diff(commands, axis=0), axis=1)) + 1]:
        segment = np.diff(path, axis=0)
        share = np.clip(np.einsum("ij,ij->i", command - path[:-1], segment)
                        / np.maximum(np.einsum("ij,ij->i", segment, segment), 1e-18), 0.0, 1.0)
        assert np.min(np.linalg.norm(path[:-1] + share[:, None] * segment - command, axis=1)) < 1e-9
    velocity = np.diff(commands, axis=0) / rig.motion.period_s
    limit = np.deg2rad(load("robot")["limits"]["max_joint_acceleration_deg_s2"])
    assert np.abs(np.diff(velocity, axis=0)).max() / rig.motion.period_s <= limit * 1.001
    rest = rig.motion.planner.plan(stopped["joint_positions_rad"],
                           [motion_step("Finish", pose["position_m"], pose["quaternion_xyzw"], "PTP")], 0.05)
    rig.motion.execute(rest, lambda: False)
    np.testing.assert_allclose(rig.chain.fk(np.array(rig.motion.status()["joint_positions_rad"]))[:3, 3],
                               pose["position_m"], atol=1e-3)


def test_motion_waits_for_braking_after_a_single_interrupt_pulse(motion_rig):
    motion = motion_rig.motion
    start = np.array(motion.row["command_rad"])
    goal = start + [0.15, 0, 0, 0, 0, 0]
    sent = False

    def pulse():
        nonlocal sent
        if sent or abs(motion.row["velocity_rad_s"][0]) < 0.08:
            return False
        sent = True
        return True

    motion.move_joints(goal, "free", pulse)
    assert sent and motion.row["plan_state"] == "stopped"
    assert not np.any(motion.row["velocity_rad_s"])
    assert start[0] < motion.row["command_rad"][0] < goal[0]


def test_brake_along_stays_on_the_path_inside_the_acceleration_limit_and_ends_at_rest():
    """Braking on a curved path follows its samples within the limit; near the end the plan's own stop is kept."""
    from src.robot.control import brake_along

    period, limit = 0.005, np.deg2rad(120.0)
    angle = np.linspace(0.0, 1.5, 600)
    samples = np.zeros((600, 6))
    samples[:, 0], samples[:, 1] = 0.6 * np.cos(angle), 0.6 * np.sin(angle)
    index = 200
    velocity = (samples[index] - samples[index - 1]) / period
    brake = brake_along(samples, index, velocity, period, limit)
    velocities = np.diff(np.vstack([samples[index], brake]), axis=0) / period
    assert np.abs(np.diff(np.vstack([velocity, velocities]), axis=0)).max() / period <= limit
    assert not np.any(velocities[-1])
    radius = np.linalg.norm(brake[:, :2], axis=1)
    assert np.abs(radius - 0.6).max() < 1e-4  # On the circle, between neighbouring samples.
    assert brake_along(samples, len(samples) - 3, velocity, period, limit) is None
    assert len(brake_along(samples, index, np.zeros(6), period, limit)) == 0


def test_motion_refuses_a_plan_outside_the_joint_limits(motion_rig):
    """Bad input is refused where it enters; the control loop keeps running and nothing moves."""
    rig = motion_rig
    start = np.array(rig.motion.status()["joint_positions_rad"])
    outside = start.copy()
    outside[1] = rig.motion.joint_limits[1, 0] - 0.01  # J2 just below its lower URDF limit
    pose = rig.motion.planner.fk(start)
    with pytest.raises(ValueError, match="starts outside the URDF joint limits"):
        rig.motion.planner.plan(outside, [motion_step("Move", pose["position_m"], pose["quaternion_xyzw"], "PTP")], 0.05)
    time.sleep(0.1)
    assert rig.motion.process.poll() is None and rig.motion.status()["fresh"]


def test_motion_reports_a_stopped_control_loop_and_refuses_later_motions():
    """An exception in a tick ends the control loop visibly: status is not fresh, names it, and motions fail."""
    home = READY_JOINTS_RAD
    motion = start_motion(functools.partial(FailingArm, home, 0.05, 1.0))
    assert motion.status()["fresh"]
    motion.receiver.join(5.0)
    assert not motion.receiver.is_alive() and motion.process.wait(5.0) != 0
    status = motion.status()
    assert not status["fresh"] and "CAN send failed" in status["fault"]
    pose = motion.planner.fk(home)
    plan = motion.planner.plan(home, [motion_step("Move", np.array(pose["position_m"]) + [0, 0, 0.02],
                                          pose["quaternion_xyzw"], "LIN")], 0.05)
    for attempt in (lambda: motion.execute(plan, lambda: False), motion.resume):
        with pytest.raises(ValueError, match="control loop stopped"):
            attempt()
    motion.close()


def test_motion_status_right_after_resume_is_the_command_the_next_plan_starts_from(motion_rig):
    """Resume continues from the measured joints; the status read right after it already reports them."""
    rig = motion_rig
    start = rig.motion.status()["joint_positions_rad"]
    pose = rig.motion.planner.fk(start)
    aside = np.array(pose["position_m"]) + [0.0, 0.05, 0.0]
    plan = rig.motion.planner.plan(start, [motion_step("Move", aside, pose["quaternion_xyzw"], "LIN")], 0.05)
    rig.motion.execute(plan, lambda: False)
    # The simulated joints still lag the command here, so Resume moves the held command.
    rig.motion.resume()
    resumed = rig.motion.status()["joint_positions_rad"]
    back = rig.motion.planner.plan(resumed, [motion_step("Back", pose["position_m"], pose["quaternion_xyzw"], "PTP")],
                           0.05)
    rig.motion.execute(back, lambda: False)


def test_control_process_follows_actions_within_the_limits_and_holds_when_they_run_out(tmp_path):
    """Waypoints and chunks are followed inside the servo limits; one that ran out holds; a bad one is refused."""
    from src.robot.arm import Action
    from src.robot.control import ArmLink, ControlSpec

    home = READY_JOINTS_RAD
    telemetry = tmp_path / "servo.ring"
    link = ArmLink(ControlSpec(functools.partial(MockArm, home, 0.05, lag_s=0.03), "teleop", telemetry, True))
    link.start()
    try:
        goal = home + np.deg2rad([5.0, 0, 0, 0, 0, 0])
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
            link.act(waypoint(goal, 0.04, "teleop", time.monotonic(), 0.1))
            time.sleep(0.02)
        np.testing.assert_allclose(link.row["command_rad"], goal, atol=1e-9)
        assert link.row["source"] == "teleop" and link.row["hold"] is None
        assert abs(link.row["command_gripper_m"] - 0.04) < 1e-9
        commands = recorded_commands(telemetry, 0)
        velocity = np.diff(commands, axis=0) / link.period_s
        assert np.abs(velocity).max() <= link.max_speed * 1.001
        assert np.abs(np.diff(velocity, axis=0)).max() / link.period_s <= link.max_acceleration * 1.001
        # The program stops sending: the target expires and the arm holds.
        link.act(waypoint(home, 0.04, "teleop", time.monotonic(), 0.1))
        time.sleep(0.4)
        assert link.row["hold"] == "expired target" and not np.any(link.row["velocity_rad_s"])
        outside = home.copy()
        outside[1] = link.joint_limits[1, 0] - 0.01
        with pytest.raises(ValueError, match="inside the model limits"):
            link.act(waypoint(outside, 0.04, "teleop", time.monotonic(), 0.1))
        with pytest.raises(ValueError, match="ArmMotion.execute"):
            link.act(waypoint(home, 0.04, "teleop", time.monotonic(), 0.1, planned=True))
        # A chunk sent once is played to its end without the program, then the arm holds.
        joints = home + np.deg2rad([[3.0, 0, 0, 0, 0, 0], [6.0, 0, 0, 0, 0, 0], [9.0, 0, 0, 0, 0, 0]])
        link.act(Action(joints, np.full(3, 0.04), "policy", time.monotonic(), 0.4, period_s=0.1))
        time.sleep(0.5)
        np.testing.assert_allclose(link.row["command_rad"], joints[-1], atol=1e-9)
        assert link.row["source"] == "policy" and link.row["hold"] is None
        time.sleep(0.3)
        assert link.row["hold"] == "expired target"
    finally:
        link.close()


def test_motion_refuses_the_gripper_while_it_reports_itself_disabled():
    """A gripper command is refused while the gripper is disabled; the arm keeps running."""
    home = READY_JOINTS_RAD
    motion = start_motion(functools.partial(DisabledGripperArm, home, 0.05, lag_s=0.03))
    try:
        with pytest.raises(ValueError, match="disabled"):
            motion.request("act", action=waypoint(None, 0.03, "program", time.monotonic(), float("inf")))
        with pytest.raises(ValueError, match="disabled"):
            motion.request("act", action=waypoint(home + 0.05, 0.03, "policy", time.monotonic(), 0.5))
        assert motion.status()["fresh"] and motion.row["command_gripper_m"] == pytest.approx(0.05)
    finally:
        motion.close()


def test_control_exits_with_an_unread_connection_and_preserves_the_last_reply(tmp_path):
    """A stalled receiver must neither delay braking and exit nor lose the final acknowledgement."""
    telemetry = tmp_path / "servo.ring"
    motion = start_motion(functools.partial(MockArm, READY_JOINTS_RAD, 0.05), telemetry)
    try:
        with motion.changed:
            # Keep the receiver from consuming updates for longer than the former socket buffer held.
            time.sleep(1.3)
            motion.connection.send(dict(kind="stop", id=44))
            motion.connection.send(None)
            assert motion.process.wait(timeout=3) == 0
            rows = read_servo_rows(telemetry, 5.0, None)
            assert rows[-1]["sequence"] > 0
            assert motion.row["t_s"] == rows[-1]["command"]["monotonic_s"]
        motion.receiver.join(3)
        assert motion.replies == {44: None}
        assert motion.stopped == "The arm control has been closed"
    finally:
        motion.close()


def test_concurrent_requests_get_their_own_reply_and_close_releases_the_connection():
    from concurrent.futures import ThreadPoolExecutor

    motion = start_motion(functools.partial(DisabledGripperArm, READY_JOINTS_RAD, 0.05))

    def request(i):
        if i % 2:
            with pytest.raises(ValueError, match="disabled"):
                motion.request("act", action=waypoint(None, 0.03, "program", time.monotonic(), float("inf")))
        else:
            motion.resume()

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(request, range(24)))
        assert not motion.replies and motion.row["command_gripper_m"] == pytest.approx(0.05)
    finally:
        motion.close()
    assert motion.connection.closed and motion.process.returncode == 0


def test_collision_model_arm_matches_the_station_kinematics():
    """The calibrated MuJoCo arm puts the TCP where the station kinematics do."""

    def tcp(xml, joints):
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[[model.joint(name).qposadr[0] for name in JOINTS]] = joints
        mujoco.mj_kinematics(model, data)
        return data.site("tcp").xpos.copy(), data.site("tcp").xmat.reshape(3, 3).copy()

    joints = np.array([0.2, 1.0, -1.2, 0.7, 0.1, -0.3])
    calibrated = tcp(arm_xml(), joints)
    raw = tcp(arm_xml(calibrated=False), joints)
    station = tcp_kinematics(joints)[0]
    np.testing.assert_allclose(calibrated[0], station[:3, 3], atol=1e-9)
    np.testing.assert_allclose(calibrated[1], station[:3, :3], atol=1e-9)
    assert np.linalg.norm(calibrated[0] - raw[0]) > 1e-3


@pytest.mark.parametrize("direction", [-1, 1])
def test_servo_brakes_a_moving_target_at_the_urdf_boundary(monkeypatch, tmp_path, direction):
    """A legal moving target must leave room to brake even if feedforward ends at the boundary."""
    module, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    bound = servo.joint_limits[0, int(direction > 0)]
    start = home.copy()
    start[0] = bound - direction * 0.15
    arm = RecordingArm(start, 0.02, lag_s=0.02, clock=clock)
    servo = module.Servo(arm, rows.append, source="teleop", clock=clock)
    servo.start()
    for tick in range(180):
        distance = min(0.15, (tick + 1) * servo.period_s)
        goal = start.copy()
        goal[0] += direction * distance
        speed = np.zeros(6)
        if distance < 0.15:
            speed[0] = direction
        servo.set_action(waypoint(goal, 0.02, "teleop", clock(), 0.1, velocity_rad_s=speed))
        servo_ticks(servo, clock, 1)
    sent = np.array([sample[0][0] for sample in arm.sent])
    assert np.all(direction * (sent - bound) <= 0)
    assert sent[-1] == pytest.approx(bound)
    velocity = np.diff(np.r_[start[0], sent]) / servo.period_s
    assert np.max(abs(velocity)) <= servo.max_speed + 1e-9
    assert np.max(abs(np.diff(velocity))) <= servo.max_acceleration * servo.period_s + 1e-9


def test_station_distinguishes_mock_feedback_from_live_can(monkeypatch):
    from webpage.station import app

    monkeypatch.setattr(app.CanLink, "state", lambda self: dict(
        interface="can0", present=True, up=True, rx_fps=2300))
    monkeypatch.setattr(app, "read_state", lambda: dict(fresh=True, simulation=True))
    page = app.create_app().test_client()
    assert page.get("/state").json["robot_link"]["status"] == "on_bus"
    monkeypatch.setattr(app, "read_state", lambda: dict(fresh=True, simulation=False))
    assert page.get("/state").json["robot_link"]["status"] == "connected"


def test_recording_dispatch_only_stops_on_explicit_stop(monkeypatch):
    from webpage.station import app

    calls = []
    client = app.create_app().test_client()
    monkeypatch.setattr(app.recording_client, "start",
                        lambda label, dataset: calls.append((label, dataset)) or dict(ok=True))
    monkeypatch.setattr(app.recording_client, "stop", lambda: calls.append("stop") or dict(ok=True))
    assert client.post("/recording", json=dict(action="start", label="reach")).status_code == 200
    for payload in (dict(action="stats"), {}, ["stop"]):
        assert client.post("/recording", json=payload).status_code == 400
    assert calls == [("reach", None)]
    assert client.post("/recording", json=dict(action="start", label="reach", dataset="trial")).status_code == 200
    assert client.post("/recording", json=dict(action="stop")).status_code == 200
    assert calls == [("reach", None), ("reach", "trial"), "stop"]


@pytest.mark.parametrize("period_s", [0.2, 0.1, 0.05, 0.01])
def test_silent_block_inside_tracking_tolerance_keeps_the_scheduled_target(monkeypatch, tmp_path, period_s):
    """A fresh stationary reading alone does not signal a driver stall."""
    from src.robot.arm import Action

    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    goal = home + [0.4, 0, 0, 0, 0, 0]
    action = Action(np.tile(goal, (4, 1)), np.full(4, 0.08), "policy", clock(), 0.5, period_s=period_s)
    with monkeypatch.context() as blocked:
        blocked.setattr(arm, "send", lambda *args: None)
        for _ in range(2):
            servo.set_action(dataclasses.replace(action, start_s=clock()))
            servo_ticks(servo, clock, 100)
        assert servo.fault is None
        np.testing.assert_allclose(servo.command, goal, atol=1e-12)
        np.testing.assert_array_equal(arm.read().joints_rad, home)
        assert servo.gripper_command == pytest.approx(0.08)
        assert arm.read().gripper_m == 0.02
        np.testing.assert_array_equal(rows[-1]["target_rad"], goal)
        np.testing.assert_array_equal(rows[99]["command_rad"], rows[-1]["command_rad"])
        assert rows[99]["command_gripper_m"] == rows[-1]["command_gripper_m"]
    for _ in range(4):
        servo.set_action(dataclasses.replace(action, start_s=clock()))
        servo_ticks(servo, clock, 100)
    np.testing.assert_allclose(arm.read().joints_rad, goal, atol=1e-6)
    assert arm.gripper_m == pytest.approx(0.08)
    speed = np.diff([row["command_rad"] for row in rows], axis=0) / servo.period_s
    assert np.abs(speed).max() <= servo.max_speed + 1e-9
    assert np.abs(np.diff(speed, axis=0)).max() <= servo.max_acceleration * servo.period_s + 1e-9


def test_planned_joints_do_not_revive_an_expired_jaw_prediction(monkeypatch, tmp_path):
    from src.robot.arm import Action
    from src.robot.control import Control

    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    ctl = Control(servo)
    monkeypatch.setattr(arm, "send", lambda *args: None)
    ctl.act(waypoint(home, 0.08, "policy", clock(), 0.02), None, None)
    for _ in range(10):
        ctl.tick()
        clock.sleep(servo.period_s)
    assert rows[-1]["hold"] == "expired target"
    held = servo.gripper_command
    plan = Action(np.tile(home, (3, 1)), None, "program", clock(), 1, period_s=servo.period_s, planned=True)
    assert ctl.act(plan, 1, np.deg2rad(load("robot")["servo"]["position_tolerance_deg"])) is None
    for _ in range(5):
        assert ctl.tick()["command_gripper_m"] == held
        clock.sleep(servo.period_s)


@pytest.mark.parametrize("delay_ticks", [1, 10, 25])
def test_delayed_samples_do_not_change_the_command_ramp(monkeypatch, tmp_path, delay_ticks):
    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    state = arm.read()

    def delayed():
        tick = len(rows) - delay_ticks
        if tick < 0:
            return state
        joints, opening, _ = arm.sent[tick]
        return dataclasses.replace(state, joints_rad=joints, gripper_m=opening, stamp_s=rows[tick]["t_s"])

    monkeypatch.setattr(arm, "read", delayed)
    goal = home + [0.4, 0, 0, 0, 0, 0]
    servo.set_action(waypoint(goal, 0.08, "policy", clock(), 2))
    servo_ticks(servo, clock, 250)
    assert all(row["measured_rad"][0] == home[0] for row in rows[:delay_ticks])
    ramp = np.arange(1, delay_ticks + 1) * servo.max_acceleration * servo.period_s**2
    np.testing.assert_allclose([row["command_rad"][0] for row in rows[:delay_ticks]], home[0] + np.cumsum(ramp))
    np.testing.assert_allclose(servo.feedback.joints_rad, goal, atol=1e-9)
    assert servo.feedback.gripper_m == pytest.approx(0.08)


def test_disabled_gripper_interrupts_a_combined_action(monkeypatch, tmp_path):
    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + 0.1, 0.04, "policy", clock(), 0.5))
    servo_ticks(servo, clock, 5)
    opening = servo.gripper_command
    read = arm.read
    monkeypatch.setattr(arm, "read", lambda: dataclasses.replace(read(), gripper_enabled=False))
    servo_ticks(servo, clock, 30)
    assert "gripper" in rows[5]["hold"] and not np.any(servo.velocity)
    assert servo.fault == rows[5]["hold"]
    assert servo.gripper_command == opening
    assert np.all(servo.command < home + 0.1)


def test_model_resampling_preserves_shared_servo_motion(monkeypatch, tmp_path):
    """The same linear path uses the ordinary servo ramp at every waypoint frequency."""
    from src.robot.arm import Action

    def trace(hz, source):
        _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path, lag_s=0.052)
        t = np.linspace(0.0, 1.0, hz + 1)
        joints = home + np.outer(t, [0.4, -0.4, 0, 0, 0, 0])
        servo.set_action(Action(joints, 0.02 + t * 0.06, source, clock(), 1, period_s=1 / hz))
        servo_ticks(servo, clock, 201)
        return np.array([[*q, jaw] for q, jaw, _ in arm.sent])

    baseline = trace(10, "teleop")
    for hz in (5, 10, 20, 30, 50, 100):
        np.testing.assert_allclose(trace(hz, "policy"), baseline, atol=1e-12)


def test_model_timing_is_independent_of_encoder_cadence_noise_and_drift(monkeypatch, tmp_path):
    def trace(every, noisy):
        _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path, lag_s=0.052)
        read = arm.read
        noise = np.random.default_rng(7).normal(0, 1e-4, 201)
        for tick in range(201):
            if tick % every == 0:
                state = read()
                if noisy:
                    joints = state.joints_rad.copy()
                    joints[0] += noise[tick]
                    joints[1] += tick * 0.000005
                    joints[2] = np.round(joints[2], 2)
                    state = dataclasses.replace(state, joints_rad=joints, velocities_rad_s=None)
            arm.read = lambda: state
            if tick % 20 == 0:
                servo.set_action(waypoint(home + 0.4, 0.08, "policy", clock(), 0.5))
            servo_ticks(servo, clock, 1)
        assert not any(row["hold"] for row in rows)
        np.testing.assert_allclose(servo.command, home + 0.4)
        return np.array([[*q, jaw] for q, jaw, _ in arm.sent])

    baseline = trace(1, False)
    for every in (1, 2, 4):
        np.testing.assert_array_equal(trace(every, True), baseline)


def test_model_with_silent_stall_beyond_tracking_tolerance_latches(monkeypatch, tmp_path):
    _, servo, arm, clock, rows, home = servo_on_mock(monkeypatch, tmp_path)
    servo.set_action(waypoint(home + [1, 0, 0, 0, 0, 0], 0.08, "policy", clock(), 2))
    servo_ticks(servo, clock, 15)
    stuck = arm.read()
    monkeypatch.setattr(arm, "read", lambda: dataclasses.replace(stuck, stamp_s=clock()))
    servo_ticks(servo, clock, 100)
    first = next(row for row in rows if row["fault"])
    assert first["tracking_error_rad"] > servo.path_tolerance
    assert "Tracking error" in servo.fault
    np.testing.assert_array_equal(first["command_rad"], stuck.joints_rad)
    np.testing.assert_array_equal(servo.command, stuck.joints_rad)
    assert not np.any(servo.velocity)


def test_controller_flags_follow_the_active_action(monkeypatch, tmp_path):
    from src.robot.telemetry import ServoTelemetry

    _, servo, arm, clock, _, home = servo_on_mock(monkeypatch, tmp_path)
    servo.record = ServoTelemetry(tmp_path / "arm.ring", 200, simulation=True)
    servo.set_action(waypoint(home, 0.02, "teleop", clock(), 1, details=dict(deadman=True)))
    servo_ticks(servo, clock, 1)
    servo.set_action(waypoint(home, 0.02, "policy", clock(), 1))
    servo_ticks(servo, clock, 1)
    first, second = read_servo_rows(servo.record.path, 5.0, None)
    assert first["command"]["deadman"] and "deadman" not in second["command"]


def test_diagnostics_exports_one_mujoco_scene_for_live_and_recorded_poses(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import gzip
    from unittest.mock import Mock

    from src.robot.model import StationModel, load_calibration
    from webpage.station import app

    monkeypatch.setattr(app, "read_state", lambda: dict(fresh=False))
    monkeypatch.setattr(app, "station_mesh", Mock(wraps=app.station_mesh))
    station = app.create_app()
    assert "mapping" not in station.test_client().get("/state").json["robot"]
    app.station_mesh.assert_not_called()
    with ThreadPoolExecutor(2) as clients:
        reply, other = clients.map(lambda _: station.test_client().get("/scene"), range(2))
    app.station_mesh.assert_called_once()
    assert reply.status_code == 200 and reply.headers["Content-Encoding"] == "gzip"
    assert other.data == reply.data
    header, raw = gzip.decompress(reply.data).split(b"\n", 1)
    scene = json.loads(header)
    vertices = np.frombuffer(raw, "<f4", scene["vertices"] * 6).reshape(-1, 6)
    indices = np.frombuffer(raw, "<u4", offset=vertices.nbytes)
    assert sum(part["count"] for part in scene["parts"]) == indices.size
    assert indices.max() == len(vertices) - 1
    assert scene["offsets"] == load_calibration()["applied_offsets_rad"]

    # Check the exported pivots and every mesh against MuJoCo with both jaw slides and recorded offsets.
    station = StationModel(xml=arm_xml(table=True, calibrated=False))
    q = np.deg2rad(load("policy")["ready_joints_deg"])
    for joints, jaw, offsets in [(q, 0.04, scene["offsets"]), (q + 0.03, 0.08, np.zeros(6))]:
        station.place(joints + offsets, jaw)
        transforms = [np.eye(4)]
        for parent, joint in zip(scene["parents"][1:], scene["joints"][1:]):
            delta = np.eye(4)
            if joint >= 0:
                axis = np.array(scene["axes"][joint])
                if joint < 6:
                    anchor = np.array(scene["anchors"][joint])
                    delta[:3, :3] = Rotation.from_rotvec(axis * (joints[joint] + offsets[joint])).as_matrix()
                    delta[:3, 3] = anchor - delta[:3, :3] @ anchor
                else:
                    delta[:3, 3] = axis * (jaw / 2 if joint == 6 else -jaw / 2)
            transforms.append(transforms[parent] @ delta)
        tcp = transforms[scene["tool"]] @ [*scene["tcp"], 1]
        np.testing.assert_allclose(tcp[:3], station.data.site("tcp").xpos, atol=1e-9)
        saved_tip = [0.025, 0.034, 0.153, 1]
        rest = np.array(scene["tool_frame"]) @ saved_tip
        replay = transforms[scene["tool"]] @ [*rest, 1]
        tool = scene["tool"]
        expected_tip = station.data.xpos[tool] + station.data.xmat[tool].reshape(3, 3) @ saved_tip[:3]
        np.testing.assert_allclose(replay[:3], expected_tip, atol=1e-9)
        for part in scene["parts"]:
            body = part["body"]
            if body == 0:
                continue
            geom = station.model.body_geomadr[body]
            mesh = station.model.geom_dataid[geom]
            faces = station.model.mesh_faceadr[mesh]
            source = station.model.mesh_vertadr[mesh] + station.model.mesh_face[faces, 0]
            expected = station.data.geom_xmat[geom].reshape(3, 3) @ station.model.mesh_vert[source]
            vertex = vertices[indices[part["first"]], :3]
            mapped = transforms[body] @ [*vertex, 1]
            np.testing.assert_allclose(mapped[:3], expected + station.data.geom_xpos[geom], atol=1e-7)


def test_replay_locates_a_later_episode_in_shared_video_and_serves_ranges(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from webpage.station import app, replay

    monkeypatch.setattr(replay, "ORIGINAL_DIR", tmp_path)
    page = app.create_app().test_client()
    assert page.get("/episodes").json["datasets"] == {}
    root = tmp_path / load("recording")["datasets"]["simulated"]
    shard = root / "meta/episodes/chunk-000"
    shard.mkdir(parents=True)
    key = "observation.images.fixed"
    info = dict(total_episodes=2, fps=20, features={key: {}},
                video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    (root / "meta/info.json").write_text(json.dumps(info))
    columns = {"episode_index": [0, 1], "tasks": [["first"], ["second"]], "length": [30, 12],
               f"videos/{key}/chunk_index": [0, 0], f"videos/{key}/file_index": [2, 2],
               f"videos/{key}/from_timestamp": [0.0, 1.5]}
    pq.write_table(pa.table(columns), shard / "file-000.parquet")
    video = root / info["video_path"].format(video_key=key, chunk_index=0, file_index=2)
    video.parent.mkdir(parents=True)
    video.write_bytes(b"abcdef")
    assert page.get("/episodes").json["datasets"] == {"simulated": 2}
    missing = page.get("/episodes/simulated/2")
    assert missing.status_code == 404 and missing.json == {"ok": False, "error": "Episode not found"}
    clip = page.get("/episodes/simulated/1").json
    assert (clip["task"], clip["fps"], clip["frames"], clip["depth_views"]) == ("second", 20, 12, [])
    view = clip["videos"]["fixed"]
    assert view["start_s"] == 1.5
    with page.get(view["url"], headers={"Range": "bytes=2-4"}) as reply:
        assert reply.status_code == 206 and reply.data == b"cde"


def test_live_and_archived_depth_show_the_same_metric_scale(tmp_path, monkeypatch):
    from data_collection.recorder import depth_writer
    from src.utils.dataset import depth_path
    from webpage.station import app, replay

    monkeypatch.setattr(replay, "ORIGINAL_DIR", tmp_path)
    root = tmp_path / load("recording")["datasets"]["simulated"]
    raw = np.array([[0, 1], [900, 65535]], dtype=np.uint16)
    stamp = time.monotonic()
    meta = dict(intrinsics=dict(height=2, width=2), scale_mm=0.1, depth_monotonic_s=stamp)
    with depth_writer(depth_path(root, 0), {"fixed": raw.shape}) as write:
        write({"fixed": (raw, meta)})
    page = app.create_app().test_client()
    saved = page.get("/episodes/simulated/0/depth/fixed/0")
    assert saved.status_code == 200 and json.loads(saved.headers["X-Frame"])["far_mm"] == 6553.5

    def read(camera, *, depth):
        assert depth
        return None, dict(received_monotonic_s=time.monotonic(), depth_raw=raw, depth=meta)

    monkeypatch.setattr(app, "read_shared", read)
    url = "/camera/fixed_gemini335l/frame?depth"
    meta["depth_monotonic_s"] = time.monotonic()
    live = page.get(url)
    assert live.data == saved.data and live.headers["X-Frame"] == saved.headers["X-Frame"]
    meta["depth_monotonic_s"] -= app.MAX_FRAME_AGE_S + 1
    assert page.get(url).status_code == 503
