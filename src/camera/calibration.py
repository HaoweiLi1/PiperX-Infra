"""Hand-eye and fixed-camera touch calibration with one ChArUco board (src.camera.board).

Hand-eye fits the camera and board poses to paired corner pixels and raw encoder joints. Touch calibration
surveys a stationary board with the measured probe tip. Both reserve independent checks and allow the operator
to verify the applied transforms with a fresh image. Re-solve recorded samples with
`python -m src.camera.calibration SESSION`.

Transforms use T_parent_child (child coordinates -> parent), metres, physical unrotated color optical axes. Nothing here
commands the robot.
"""

import argparse
import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, cast

import cv2
import numpy as np
import yaml

from src.camera.board import Board, observe_board
from src.camera.camera import rotate_180
from src.utils.config import load
from src.utils.paths import LOGS_DIR, REPO_ROOT, atomic_write_json, record_path

FEEDBACK_MAX_AGE_S = load("robot")["protection"]["feedback_max_age_s"]
# Sample counts, stillness and the reference error of a calibration session (camera.yaml).
SESSION = load("camera")["calibration_session"]

# Key in config/camera.yaml of the camera whose calibration places observations in base_link.
FIXED_CAMERA_ID = "fixed_gemini335l"
# Calibration needs tighter image/robot alignment than ordinary visual observations.
MAX_IMAGE_AGE_S = 0.25
MAX_IMAGE_FEEDBACK_SKEW_S = 0.10
MAX_CORNER_MOTION_PX = 3.0
TOUCH_IDS = SESSION["touch_fit"] + SESSION["touch_holdout"]


def homogeneous(rotation, translation) -> np.ndarray:
    """Return the rigid 4x4 transform of a 3x3 rotation and a translation vector."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation).reshape(3)
    return matrix


class CalibrationDumper(yaml.SafeDumper):
    """Emit a standalone calibration block without anchors shared with other camera blocks."""

    def ignore_aliases(self, data):
        """Repeat values so insertion cannot duplicate an existing YAML anchor name."""
        return True


def _matrix(vector) -> np.ndarray:
    """Return the rigid transform of a rotation vector and a translation."""
    return homogeneous(cv2.Rodrigues(vector[:3])[0], vector[3:6])


def _vector(transform) -> np.ndarray:
    """Return the rotation vector and the translation of a rigid transform."""
    return np.r_[cv2.Rodrigues(transform[:3, :3])[0].ravel(), transform[:3, 3]]


def _rotation(matrix) -> np.ndarray:
    """Return the rotation nearest to a 3x3 matrix."""
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


class HandEye:
    """Solve one camera's place from board pictures at several arm poses."""

    def __init__(self, fixed: bool, k, distortion, board: Board):
        """`fixed`: the camera stands still and the board moves with link6; otherwise the other way round."""
        from src.robot.ik import Chain

        self.fixed, self.board = fixed, board
        self.k, self.distortion = np.asarray(k, float), np.asarray(distortion, float)
        self.chain = Chain.station()
        self.link6_tcp_inverse = np.linalg.inv(self.chain.tool)

    @classmethod
    def from_profile(cls, profile):
        """Build the camera model in the sensor's unrotated optical frame."""
        intr = profile["intrinsics"]
        k = [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]]
        return cls(profile["mount"] == "fixed", k, profile["distortion"], Board(profile["board"]))

    def arm(self, joints_rad) -> np.ndarray:
        """Return the arm's transform between the camera's parent and the board's parent at encoder joints."""
        base_link6 = self.chain.fk(np.asarray(joints_rad, float)) @ self.link6_tcp_inverse
        return base_link6 if self.fixed else np.linalg.inv(base_link6)

    def observations(self, samples):
        """Keep the same per-picture corner order for fitting and held-out errors."""
        return [self.board.points[s["ids"]] for s in samples], np.concatenate([s["corners"] for s in samples])

    def reprojection(self, arms, points, corners, camera, board):
        """Project all visible corners together, preserving their sample order and depths."""
        poses = np.linalg.inv(camera) @ arms @ board
        xyz = np.concatenate([p @ pose[:3, :3].T + pose[:3, 3] for p, pose in zip(points, poses)])
        pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.k, self.distortion)[0]
        return pixels.reshape(-1, 2) - corners, xyz[:, 2]

    def board_poses(self, sample):
        """Return both planar pose candidates and their reprojection errors in pixels."""
        _, rotations, translations, errors = cv2.solvePnPGeneric(
            self.board.points[sample["ids"]], np.asarray(sample["corners"], float), self.k, self.distortion,
            flags=cv2.SOLVEPNP_IPPE)
        poses = [homogeneous(cv2.Rodrigues(r)[0], t.ravel()) for r, t in zip(rotations, translations)]
        return poses, errors.ravel()

    @staticmethod
    def start(arm_poses, seen):
        """Resolve the two planar poses per picture with each closed-form hand-eye method."""
        arms = np.linalg.inv(arm_poses)
        estimates = []
        for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_DANIILIDIS):
            chosen = [poses[0] for poses in seen]
            for iteration in range(5):
                rotation, translation = cv2.calibrateHandEye(
                    arms[:, :3, :3], arms[:, :3, 3],
                    [pose[:3, :3] for pose in chosen], [pose[:3, 3] for pose in chosen], method=method)
                if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
                    break
                camera = homogeneous(_rotation(rotation), translation)
                # The median of each matrix entry ignores mirrored pictures.
                middle = np.median(arms @ camera @ chosen, axis=0)
                board = homogeneous(_rotation(middle[:3, :3]), middle[:3, 3])
                expected = np.linalg.inv(arms @ camera) @ board
                updated = [min(poses, key=lambda pose: np.linalg.norm(pose[:3, :3] - target[:3, :3]))
                           for poses, target in zip(seen, expected)]
                if iteration == 4 or all(a is b for a, b in zip(chosen, updated)):
                    estimates.append((camera, board))
                    break
                chosen = updated
        return estimates

    def fit(self, samples, arms):
        """Fit camera and board poses while keeping the station kinematics fixed."""
        from scipy.optimize import least_squares

        points, corners = self.observations(samples)

        def residuals(x):
            return self.reprojection(arms, points, corners, _matrix(x[:6]), _matrix(x[6:]))[0].ravel()

        starts = self.start(arms, [self.board_poses(sample)[0] for sample in samples])
        if not starts:
            raise ValueError("The poses do not determine the camera; record more varied ones")
        seeds = (np.r_[_vector(camera), _vector(board)] for camera, board in starts)
        fits = (least_squares(residuals, x, x_scale="jac", max_nfev=100) for x in seeds)
        solution = min(fits, key=lambda fit: fit.cost)
        return _matrix(solution.x[:6]), _matrix(solution.x[6:])

    def point_errors(self, samples, arms, camera, board) -> list[float]:
        """Return each sample's largest corner error across the line of sight, metres at the board."""
        points, corners = self.observations(samples)
        pixels, depth = self.reprojection(arms, points, corners, camera, board)
        errors = np.linalg.norm(pixels / self.k.diagonal()[:2] * depth[:, None], axis=1)
        offsets = np.cumsum([len(p) for p in points[:-1]])
        return [float(view.max()) for view in np.split(errors, offsets)]

    def solve(self, samples) -> dict:
        """Return the hand-eye transforms and the errors of every pose."""
        from scipy.spatial.transform import Rotation

        train = [sample for sample in samples if sample["split"] == "calibration"]
        holdout = [sample for sample in samples if sample["split"] == "holdout"]
        if len(train) < SESSION["training_poses"] or len(holdout) < SESSION["holdout_poses"]:
            raise ValueError(f"Record {SESSION['training_poses']} poses to fit and {SESSION['holdout_poses']} to check")
        all_arms = np.array([self.arm(s["joint_positions_rad"]) for s in samples])
        arms = all_arms[[s["split"] == "calibration" for s in samples]]
        turns = Rotation.from_matrix(arms[0, :3, :3].T @ arms[1:, :3, :3]).as_rotvec()
        excitation = np.linalg.svd(turns, compute_uv=False)
        if excitation[1] < SESSION["min_rotation_rad"]:
            raise ValueError("The poses are too alike: turn the gripper about at least two different axes")
        camera, board = self.fit(train, arms)
        errors = self.point_errors(samples, all_arms, camera, board)
        return solution_report("hand-eye", samples, camera, board, errors,
                               self.fixed, rotation_excitation=excitation.tolist())

    def solve_touch(self, samples, touch) -> dict:
        """Fit the stationary board to the measured probe positions, then locate the camera from its first view."""
        tip = self.chain.tool[:, 3].copy()
        tip[2] += touch["tip_offset_mm"] / 1000
        measured = np.array([(self.arm(s["joint_positions_rad"]) @ tip)[:3] for s in samples])
        points = self.board.points[[s["corner_id"] for s in samples]]
        fit = [s["split"] == "calibration" for s in samples]
        a, b = points[fit], measured[fit]
        rotation = _rotation((b - b.mean(0)).T @ (a - a.mean(0)))
        board = homogeneous(rotation, b.mean(0) - rotation @ a.mean(0))
        errors = np.linalg.norm(points @ rotation.T + board[:3, 3] - measured, axis=1)
        poses, errors_px = self.board_poses(touch["reference"])
        camera = board @ np.linalg.inv(poses[0])
        repeat, = self.point_errors([touch["check"]], np.eye(4)[None], camera, board)
        return solution_report("touch-board", samples, camera, board, errors, True,
                               repeat_error_m=repeat, tip_offset_mm=touch["tip_offset_mm"],
                               pose_margin_px=float(errors_px[1] - errors_px[0]))


def solution_report(method, samples, camera, board, errors, fixed, **details):
    """Compare the largest held-out error to the station reference. The operator decides whether to apply."""
    residuals = [dict(sample_id=s["sample_id"], split=s["split"], point_max_m=float(error))
                 for s, error in zip(samples, errors)]
    checked = [r["point_max_m"] for r in residuals if r["split"] == "holdout"]
    touch = method == "touch-board"
    largest = max(*checked, details["repeat_error_m"]) if touch else max(checked)
    return dict(
        method=method,
        parent_frame="base_link" if fixed else "link6",
        child_frame="camera_color_optical",
        T_reference_camera=camera.tolist(),
        board_pose=dict(parent_frame="link6" if fixed and not touch else "base_link", T_parent_board=board.tolist()),
        calibration_samples=len(samples) - len(checked),
        heldout_samples=len(checked),
        residuals=residuals,
        heldout_max_error_m=largest,
        validation_passed=largest <= SESSION["reference_point_error_m"],
        reference_point_error_m=SESSION["reference_point_error_m"],
        validation_scope="probe_holdout_and_board_repeatability" if touch else "hand_eye_heldout_poses",
        joint_calibration=load("robot")["pose_calibration"]["name"],
        **details,
    )


class FeedbackStability:
    """Independent from board visibility: a touching finger may obscure corners."""

    def __init__(self):
        """Start with an empty feedback history."""
        self.history = deque()

    def update(self, robot, now=None) -> bool | None:
        """Return stability of fresh joints, or None for no new sample while feedback is still fresh."""
        now = time.monotonic() if now is None else now
        if robot is None or not 0 <= now - robot["stamp"] <= FEEDBACK_MAX_AGE_S:
            self.history.clear()
            return False
        if self.history and robot["stamp"] <= self.history[-1]["stamp"]:
            return None  # Repeated feedback neither establishes nor breaks stationarity.
        if self.history:
            first = self.history[0]
            opening, previous = robot.get("gripper_opening_m"), first.get("gripper_opening_m")
            if (
                robot["stamp"] - self.history[-1]["stamp"] > FEEDBACK_MAX_AGE_S
                or np.max(np.abs(np.asarray(robot["joints"]) - first["joints"]))
                > np.deg2rad(SESSION["still_joint_deg"])
                or (opening is not None and previous is not None
                    and abs(opening - previous) > SESSION["still_gripper_m"])
            ):
                self.history.clear()
        self.history.append(robot)
        still_s = SESSION["still_duration_s"]
        while len(self.history) > 1 and robot["stamp"] - self.history[1]["stamp"] >= still_s:
            self.history.popleft()
        return robot["stamp"] - self.history[0]["stamp"] >= still_s


class RobotReader:
    """Read the arm's measured encoder joints; `feedback` returns the latest robot state."""

    def __init__(self, feedback: Callable[[], dict]):
        """Keep the feedback source."""
        self.feedback = feedback

    def read(self) -> dict:
        """Return the real arm's fresh joints (radians) and jaw opening (metres) with their receive time."""
        feedback = self.feedback()
        if not feedback["fresh"]:
            raise ValueError("Fresh robot feedback is required for calibration")
        if feedback["simulation"]:
            # A simulated arm's joints would be fitted to the real camera's pictures and written to camera.yaml.
            raise ValueError("The servo drives a simulated arm; calibration needs the real arm's joints")
        return dict(joints=feedback["joint_positions_rad"], gripper_opening_m=feedback.get("gripper_opening_m"),
                    stamp=feedback["received_monotonic_s"])


def corner_motion(previous, current) -> float:
    """Return the largest motion in pixels of the corners two pictures share; infinity when they share few."""
    common, left, right = np.intersect1d(previous["ids"], current["ids"], return_indices=True)
    if len(common) < 4:
        return float("inf")
    return float(np.linalg.norm(previous["corners"][left] - current["corners"][right], axis=1).max())


def capture_contact(reader):
    """Sample the settled probe even while it obscures the board."""
    feedback = FeedbackStability()
    deadline = time.monotonic() + SESSION["sample_wait_s"]
    while time.monotonic() < deadline:
        robot = reader.read()
        if feedback.update(robot):
            return robot
        time.sleep(SESSION["poll_s"])
    raise TimeoutError("No stationary feedback for the probe")


def capture_board(capture, board, reader):
    """Return one settled picture of the board with the joints of its moment, after an explicit command.

    A timeout names the last reason a frame was refused.
    """
    deadline = time.monotonic() + SESSION["sample_wait_s"]
    last_index, first, reason = -1, None, "No new camera frame"
    feedback = FeedbackStability()
    next_detection = time.monotonic()
    interval_s = SESSION["detect_interval_s"]
    while time.monotonic() < deadline:
        stable = reader is None or feedback.update(reader.read())
        if stable is None:
            time.sleep(SESSION["poll_s"])
            continue
        if not stable:
            first = None
        if time.monotonic() < next_detection:
            time.sleep(SESSION["poll_s"])
            continue
        next_detection = time.monotonic() + interval_s
        frame = capture.latest(last_index)
        if frame is None:
            time.sleep(SESSION["poll_s"])
            continue
        last_index = frame["frame_index"]
        observation = observe_board(frame["rgb"], board)
        stamp = frame["color_stamp_us"] / 1e6
        if observation["reason"] is not None or not 0 <= time.time() - stamp <= MAX_IMAGE_AGE_S:
            reason = observation["reason"] or "The camera frame is stale"
            first = None
            continue
        if not stable:
            reason, first = "The arm is still moving; let go and wait until it settles", None
            continue
        robot = None
        if reader is not None:
            image_monotonic = stamp + time.monotonic() - time.time()
            if not feedback.history[0]["stamp"] <= image_monotonic <= feedback.history[-1]["stamp"]:
                reason, first = "Camera frame is outside the stationary feedback history", None
                continue
            robot = min(feedback.history, key=lambda sample: abs(sample["stamp"] - image_monotonic))
            if abs(robot["stamp"] - image_monotonic) > MAX_IMAGE_FEEDBACK_SKEW_S:
                reason, first = "Camera frame and robot feedback are not synchronized", None
                continue
        if first is None or corner_motion(first[1], observation) > MAX_CORNER_MOTION_PX:
            reason = "The board image is still changing"
            first = (stamp, observation)
        if stamp - first[0] >= SESSION["still_duration_s"]:
            return frame, observation, robot
    raise TimeoutError(f"No fresh stationary board sample within {SESSION['sample_wait_s']:g} s: {reason}")


class SharedCalibrationCapture:
    """Restore physical, unrotated SDK RGB and timestamps from shared BGR."""

    def __init__(self, read_frame):
        """Read ``(BGR picture, metadata)`` with the given call; no stream signature is known yet."""
        self.read_frame = read_frame
        self.signature = None

    def read(self):
        """Return a fresh sensor-frame RGB picture and check it against the session's optical parameters."""
        image, meta = self.read_frame()
        if not 0 <= time.monotonic() - meta["received_monotonic_s"] <= MAX_IMAGE_AGE_S:
            raise TimeoutError("Calibration requires a fresh shared camera frame")
        intr = dict(meta["calibration"]["rgb"])
        distortion = list(meta["calibration"]["rgb_distortion"])
        rotation = meta.get("rotation_deg", 0)
        if rotation == 180:
            image = rotate_180(image, intr, distortion)
        elif rotation != 0:
            raise ValueError("Unsupported camera rotation")
        signature = (meta["camera_id"], meta.get("device_info"), intr, distortion)
        if self.signature is None:
            self.signature = signature
        elif signature != self.signature:
            raise ValueError("Camera device or parameters changed; start a new calibration session")
        return dict(
            rgb=np.ascontiguousarray(image[..., ::-1]),
            frame_index=meta["sequence"],
            color_stamp_us=meta["sdk_timestamp_us"],
        )

    def latest(self, last_index):
        """Return a new frame after the given index, or None when no new sample is available."""
        try:
            frame = self.read()
        except TimeoutError:
            return None
        return frame if frame["frame_index"] != last_index else None


class CalibrationSession:
    """One operator calibration session of the page: capture, solve, validate and apply."""
    def __init__(self, frames: Callable[[str], Callable[[], tuple]] | None, root=REPO_ROOT, reader=None):
        """`frames` returns the call that reads a camera's shared picture; `reader` the arm's joints. Start inactive."""
        self.root = Path(root)
        self.config_path = self.root / "config/camera.yaml"
        self.frames = frames
        self.camera_id = FIXED_CAMERA_ID
        self.reader = reader
        self.lock = threading.Lock()
        self.active = False
        self.result = None
        self.output: Path | None = None
        self.applied = False
        self.samples: list[dict] = []
        self.verification = None
        self._modified_ns = None

    def cameras(self) -> dict:
        """Observe CLI applications between requests without parsing the YAML at every page poll."""
        modified_ns = self.config_path.stat().st_mtime_ns
        if modified_ns != self._modified_ns:
            self._cameras = yaml.safe_load(self.config_path.read_text())["cameras"]
            self._modified_ns = modified_ns
        return self._cameras

    def state(self) -> dict:
        """Return calibration progress, recorded poses and validation results for the web page."""
        cameras = self.cameras()
        methods = {name: camera["calibration"]["extrinsics"]["method"]
                   for name, camera in cameras.items() if camera["calibration"]}
        state = dict(
            active=self.active,
            busy=self.lock.locked(),
            cameras=list(cameras),
            fixed_cameras=[name for name, camera in cameras.items() if camera["mount"] == "fixed"],
            calibration_methods=methods,
            verification=self.verification,
        )
        if self.output is None:
            return state
        count = len(self.samples)
        return dict(
            state,
            camera_id=self.camera_id,
            fixed=self.solver.fixed,
            method="touch-board" if self.touch else "hand-eye",
            tip_offset_mm=self.touch["tip_offset_mm"] if self.touch else None,
            next_corner_id=TOUCH_IDS[count] if self.touch and count < len(TOUCH_IDS) else None,
            applied=self.applied,
            output=str(self.output),
            result=self.result,
            samples=[{k: s[k] for k in ("sample_id", "split", "corner_id") if k in s} for s in self.samples],
            required=self.required,
        )

    def camera(self, camera_id):
        """Return the requested stream and its settings for either calibration or verification."""
        if self.active:
            raise ValueError("End the current calibration session first")
        settings = self.cameras().get(camera_id)
        if settings is None:
            raise ValueError("Choose a camera of camera.yaml")
        capture = SharedCalibrationCapture(self.frames(camera_id))
        capture.read()
        if capture.signature[0] != camera_id:
            raise ValueError("Shared camera does not match camera.yaml")
        return capture, settings

    def start(self, camera_id: str, method="hand-eye", tip_offset_mm=None) -> None:
        """Start a session. For a probe, measure the tip offset in mm from the TCP along link6 +Z."""
        capture, settings = self.camera(camera_id)
        name, device, intrinsics, distortion = capture.signature
        profile = dict(
            schema="piperx-infra-camera-calibration", camera_id=name, mount=settings["mount"],
            device_info=dict(device or {}), recorded_at=datetime.now(timezone.utc).isoformat(),
            intrinsics=intrinsics, distortion=distortion, intrinsic_source="Orbbec SDK factory color parameters",
            optical_frame="camera_color_optical", extrinsics=None, board=load("camera")["board"],
        )
        if settings["mount"] == "wrist":
            profile.update(parent_frame="link6", child_frame="camera_color_optical", source="hand_eye")
        solver = HandEye.from_profile(profile)
        touch = None
        if method == "touch-board":
            if settings["mount"] != "fixed":
                raise ValueError("Touch calibration requires a fixed camera")
            if type(tip_offset_mm) not in (float, int) or not np.isfinite(tip_offset_mm):
                raise ValueError("Enter the measured tip offset from the TCP in mm")
            frame, observation, _ = capture_board(capture, solver.board, None)
            if not set(TOUCH_IDS).issubset(observation["ids"]):
                raise ValueError("Show all probe corners in the reference image")
            touch = dict(tip_offset_mm=tip_offset_mm)
        elif method != "hand-eye":
            raise ValueError("Choose hand-eye or touch-board")
        self.camera_id, self.capture = camera_id, capture
        self._prepare(profile, solver, [], touch)
        self.output = record_path(self.root / LOGS_DIR.relative_to(REPO_ROOT) / "calibration" / camera_id)
        if touch:
            self.anchor = frame, observation
            touch["reference"] = self.save_image("reference", frame, observation)
        self.active = True
        self.persist()

    def _prepare(self, profile: dict, solver: HandEye, samples: list[dict], touch) -> None:
        """Set up the solver of a profile's camera with the given samples."""
        self.profile, self.samples, self.result, self.applied = profile, samples, None, False
        self.solver = solver
        self.touch, self.anchor, self.verification = touch, None, None
        if touch:
            self.required = dict(training=len(SESSION["touch_fit"]), holdout=len(SESSION["touch_holdout"]))
        else:
            self.required = dict(training=SESSION["training_poses"], holdout=SESSION["holdout_poses"])

    @classmethod
    def recorded(cls, directory: Path) -> "CalibrationSession":
        """Return a recorded session, to solve it again with the joint calibration in force now."""
        saved = json.loads((directory / "session.json").read_text())
        session = cls(None)
        session.camera_id, session.output = saved["profile"]["camera_id"], directory
        session._prepare(saved["profile"], HandEye.from_profile(saved["profile"]), saved["samples"], saved.get("touch"))
        return session

    def persist(self):
        """Save the current session and candidate profile to its runtime record directory."""
        record = dict(profile=self.profile, samples=self.samples, touch=self.touch)
        atomic_write_json(cast(Path, self.output) / "session.json", record)

    def preview(self):
        """Return the touch reference or a live image with detected corners."""
        if not self.active:
            raise ValueError("Start a calibration session first")
        if self.touch:
            return self.anchor
        frame = self.capture.read()
        return frame, observe_board(frame["rgb"], self.solver.board)

    def save_image(self, name, frame, observation):
        """Keep the optical image and the pixel measurements used by the solver."""
        path = cast(Path, self.output) / f"{name}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {path}")
        return dict(image=path.name, image_stamp_unix_s=frame["color_stamp_us"] / 1e6,
                    corners=observation["corners"].tolist(), ids=observation["ids"].tolist())

    def sample(self):
        """Record one settled touch or hand-eye pose, reserving the final measurements for checks."""
        count = len(self.samples)
        if count >= sum(self.required.values()):
            raise ValueError("All poses are recorded")
        if self.touch:
            robot = capture_contact(self.reader)
            sample = dict(corner_id=TOUCH_IDS[count])
        else:
            frame, observation, robot = capture_board(self.capture, self.solver.board, self.reader)
            sample = self.save_image(f"sample-{count + 1:03d}", frame, observation)
        self.samples.append(dict(
            sample,
            sample_id=count + 1,
            split="calibration" if count < self.required["training"] else "holdout",
            joint_positions_rad=list(robot["joints"]),
            gripper_opening_m=robot["gripper_opening_m"],
            robot_stamp_monotonic_s=robot["stamp"],
        ))
        self.result = self.profile["extrinsics"] = None
        self.persist()

    def undo(self):
        """Remove the last recorded pose so that it can be recorded again."""
        if not self.samples:
            raise ValueError("No recorded pose to undo")
        self.samples.pop()
        self.result = self.profile["extrinsics"] = None
        self.persist()

    def solve(self):
        """Compute and persist candidate extrinsics and their holdout checks."""
        if self.touch:
            if len(self.samples) != len(TOUCH_IDS):
                raise ValueError("Record all touch points first")
            if self.active:
                frame, observation, _ = capture_board(self.capture, self.solver.board, None)
                self.touch["check"] = self.save_image("check", frame, observation)
            elif "check" not in self.touch:
                raise ValueError("The saved session has no final check image")
            result = self.solver.solve_touch(self.samples, self.touch)
        else:
            result = self.solver.solve(self.samples)
        self.result = self.profile["extrinsics"] = result
        if not self.solver.fixed:
            self.profile.update(T_link6_camera=self.result["T_reference_camera"],
                                validation_passed=self.result["validation_passed"])
        self.persist()
        atomic_write_json(cast(Path, self.output) / "report.json", self.result)

    def apply(self):
        """Save the solved extrinsics; the operator has seen its held-out errors against the reference."""
        if self.result is None:
            raise ValueError("Solve the calibration first")
        source = self.config_path.read_text()
        config = yaml.safe_load(source)
        atomic_write_json(
            cast(Path, self.output) / "previous_calibration.json",
            config["cameras"][self.camera_id]["calibration"],
        )
        # Replace only the calibration block, preserving hand-edited settings and comments.
        node = yaml.compose(source)
        for key in ("cameras", self.camera_id):
            node = next(value for name, value in node.value if name.value == key)
        key, value = next(pair for pair in node.value if pair[0].value == "calibration")
        end_line = value.end_mark.line
        if isinstance(value, yaml.ScalarNode) or value.flow_style:
            end_line += 1
        lines = source.splitlines(keepends=True)
        # The block ends at the next key; comments and blank lines before that key belong to it.
        while end_line > key.start_mark.line + 1 and lines[end_line - 1].strip()[:1] in ("", "#"):
            end_line -= 1
        # The device serial belongs only to local session records and the ignored device mapping.
        profile = {key: value for key, value in self.profile.items() if key != "device_info"}
        calibration = yaml.dump(profile, Dumper=CalibrationDumper, sort_keys=False, allow_unicode=True)
        replacement = " " * key.start_mark.column + "calibration:\n"
        replacement += "".join(
            " " * (key.start_mark.column + 2) + line for line in calibration.splitlines(keepends=True)
        )
        temporary = self.config_path.with_name(".camera.yaml.tmp")
        updated = "".join(lines[: key.start_mark.line]) + replacement + "".join(lines[end_line:])
        yaml.safe_load(updated)
        temporary.write_text(updated)
        os.replace(temporary, self.config_path)
        self.cameras()
        self.applied = True
        self.active = False
        self.anchor = None

    def verify(self, camera_id):
        """Project a new observation with an applied calibration, without fitting or writing anything."""
        self.verification = None
        capture, settings = self.camera(camera_id)
        profile = settings["calibration"]
        if not profile:
            raise ValueError("Apply a calibration first")
        result = profile["extrinsics"]
        solver = HandEye.from_profile(profile)
        touch = result["method"] == "touch-board"
        _, observation, robot = capture_board(capture, solver.board, None if touch else self.reader)
        arm = np.eye(4) if touch else solver.arm(robot["joints"])
        camera = np.asarray(result["T_reference_camera"])
        board = np.asarray(result["board_pose"]["T_parent_board"])
        error, = solver.point_errors([observation], arm[None], camera, board)
        reference = SESSION["reference_point_error_m"]
        self.verification = dict(camera_id=camera_id, method=result["method"], point_max_m=error,
                                 reference_point_error_m=reference, validation_passed=error <= reference)

    def command(self, data):
        """Called under the session lock by the HTTP layer."""
        action = data.get("action")
        if action == "start":
            self.start(data.get("camera"), data.get("method", "hand-eye"), data.get("tip_offset_mm"))
            return
        if action == "verify":
            self.verify(data.get("camera"))
            return
        if not self.active:
            raise ValueError("Start a calibration session first")
        if action == "capture":
            self.sample()
        elif action == "undo":
            self.undo()
        elif action == "solve":
            self.solve()
        elif action == "apply":
            self.apply()
        elif action == "end":
            self.active = False
            self.anchor = None
        else:
            raise ValueError("Unknown calibration action")


def summary(result: dict) -> str:
    """Return the largest held-out error of the recorded session in mm."""
    return (f"Largest check error {result['heldout_max_error_m'] * 1000:.1f} mm "
            f"(reference {result['reference_point_error_m'] * 1000:g} mm)")


def main():
    """Solve a recorded session again, and with --apply write its camera's calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="logs/calibration/CAMERA/SESSION")
    parser.add_argument("--apply", action="store_true", help="write the result to config/camera.yaml")
    args = parser.parse_args()
    session = CalibrationSession.recorded(args.session)
    session.solve()
    print(f"{session.camera_id}, joints as in {session.result['joint_calibration']}\n{summary(session.result)}")
    if args.apply:
        session.apply()


if __name__ == "__main__":
    main()
