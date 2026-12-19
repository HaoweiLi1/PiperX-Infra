"""Hand-eye calibration of the station's cameras with one small ChArUco board (src.camera.board).

A fixed camera watches the board fastened to the gripper; the wrist camera watches the board lying on the table. The
operator brings the arm to varied poses by hand; each sample is one settled picture with the encoder joints of its
moment. `solve` finds where the camera is (on `base_link`, or on `link6` for the wrist camera) and where the board is
from all corner pixels together, then measures the error on poses that were not fitted. The same samples also tell
whether the joint origins of config/robot.yaml `pose_calibration` are right: `joint_check` is their correction for J2 to
J5 that would fit best. It is only reported: the joints are corrected first, then `python -m src.camera.calibration
SESSION --apply` solves the recorded samples again.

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
from types import SimpleNamespace
from typing import Callable, cast

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.camera.board import Board, observe_board
from src.robot.ik import Chain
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
# Joints whose origins the samples can check. An error of J1 looks like a turned camera, one of J6 like a turned board.
CHECKED_JOINTS = (1, 2, 3, 4)
# Largest joint correction the check looks for.
MAX_CORRECTION_RAD = np.deg2rad(20)
# J4 corrections from which the fits start. With an origin 10 degrees off (found 2026-12-03) a fit from zero can end in a
# mirrored solution, so the later groups are tried when no solution of the earlier ones explains the pictures.
WRIST_STARTS_DEG = ((0, -10, 10), (-15, -5, 5, 15))
# A solution with a larger corner error than this, RMS pixels, is a wrong one; real joint errors stay below it.
MAX_WRONG_RMS_PX = 5.0


def rigid_transform(value) -> np.ndarray:
    """Return value as a float 4x4 matrix after checking that it is a finite rigid transform."""
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5)
    ):
        raise ValueError("Expected a finite rigid 4x4 transform in metres")
    return matrix


def homogeneous(rotation, translation) -> np.ndarray:
    """Return the rigid 4x4 transform of a 3x3 rotation and a translation vector."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation).reshape(3)
    return rigid_transform(matrix)


class CalibrationDumper(yaml.SafeDumper):
    """Emit a standalone calibration block without anchors shared with other camera blocks."""

    def ignore_aliases(self, data):
        """Repeat values so insertion cannot duplicate an existing YAML anchor name."""
        return True


def _matrix(vector) -> np.ndarray:
    """Return the rigid transform of a rotation vector and a translation."""
    return homogeneous(Rotation.from_rotvec(vector[:3]).as_matrix(), vector[3:6])


def _vector(transform) -> np.ndarray:
    """Return the rotation vector and the translation of a rigid transform."""
    return np.r_[Rotation.from_matrix(transform[:3, :3]).as_rotvec(), transform[:3, 3]]


def _rotation(matrix) -> np.ndarray:
    """Return the rotation nearest to a 3x3 matrix."""
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


class HandEye:
    """Solve one camera's place from board pictures at several arm poses."""

    def __init__(self, fixed: bool, k, distortion, board: Board):
        """`fixed`: the camera stands still and the board moves with link6; otherwise the other way round."""
        self.fixed, self.k, self.distortion, self.board = fixed, np.asarray(k, float), np.asarray(distortion, float), board
        self.chain = Chain.station()
        self.link6_tcp_inverse = np.linalg.inv(self.chain.tool)

    def arm(self, joints_rad, correction_rad) -> np.ndarray:
        """Return the arm's transform between the camera's parent and the board's parent at encoder joints."""
        base_link6 = self.chain.fk(np.asarray(joints_rad, float) + correction_rad) @ self.link6_tcp_inverse
        return base_link6 if self.fixed else np.linalg.inv(base_link6)

    def board_points(self, samples, camera, board, correction_rad) -> list[np.ndarray]:
        """Return the seen corners of every sample in camera coordinates, metres."""
        camera_inverse, points = np.linalg.inv(camera), []
        for sample in samples:
            pose = camera_inverse @ self.arm(sample["joint_positions_rad"], correction_rad) @ board
            points.append(self.board.points[sample["ids"]] @ pose[:3, :3].T + pose[:3, 3])
        return points

    def pixel_errors(self, samples, camera, board, correction_rad) -> list[np.ndarray]:
        """Return predicted minus seen corner pixels of every sample (N x 2)."""
        return [cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.k, self.distortion)[0].reshape(-1, 2)
                - np.asarray(sample["corners"], float)
                for sample, points in zip(samples, self.board_points(samples, camera, board, correction_rad))]

    def start(self, samples, correction_rad) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return first estimates of the camera and the board, one per closed-form method that has a solution.

        A small flat board seen from afar has two possible poses in one picture; the poses of the other pictures tell
        which one is right.
        """
        arms, seen = [], []
        for sample in samples:
            _, rotations, translations, _ = cv2.solvePnPGeneric(
                self.board.points[sample["ids"]], np.asarray(sample["corners"], float), self.k, self.distortion,
                flags=cv2.SOLVEPNP_IPPE)
            seen.append([homogeneous(cv2.Rodrigues(rotation)[0], translation.ravel())
                         for rotation, translation in zip(rotations, translations)])
            arms.append(np.linalg.inv(self.arm(sample["joint_positions_rad"], correction_rad)))
        estimates = []
        for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_DANIILIDIS):
            chosen = [poses[0] for poses in seen]
            for _ in range(5):
                rotation, translation = cv2.calibrateHandEye(
                    [arm[:3, :3] for arm in arms], [arm[:3, 3] for arm in arms],
                    [pose[:3, :3] for pose in chosen], [pose[:3, 3] for pose in chosen], method=method)
                if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
                    break
                camera = homogeneous(_rotation(rotation), translation)
                boards = [arm @ camera @ pose for arm, pose in zip(arms, chosen)]
                # The median of each matrix entry ignores mirrored pictures.
                middle = np.median(boards, axis=0)
                board = homogeneous(_rotation(middle[:3, :3]), middle[:3, 3])
                expected = [np.linalg.inv(arm @ camera) @ board for arm in arms]
                chosen = [min(poses, key=lambda pose: np.linalg.norm(pose[:3, :3] - target[:3, :3]))
                          for poses, target in zip(seen, expected)]
            else:
                estimates.append((camera, board))
        return estimates

    def fit(self, samples, joints: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the camera, the board, the joint corrections and their standard errors (radians).

        With joints False the corrections stay zero.
        """
        def unpack(x):
            """Return the transforms and the six corrections of a parameter vector."""
            correction = np.zeros(6)
            if joints:
                correction[list(CHECKED_JOINTS)] = x[12:]
            return _matrix(x[:6]), _matrix(x[6:12]), correction

        def residuals(x):
            """Return all pixel errors."""
            return np.concatenate(self.pixel_errors(samples, *unpack(x))).ravel()

        limit = np.full(12 + (len(CHECKED_JOINTS) if joints else 0), np.inf)
        limit[12:] = MAX_CORRECTION_RAD
        solutions = []
        for group in WRIST_STARTS_DEG if joints else ((0,),):
            for wrist_deg in group:
                correction = np.zeros(6)
                correction[3] = np.deg2rad(wrist_deg)
                solutions += [least_squares(residuals, np.r_[_vector(camera), _vector(board),
                                                             correction[list(CHECKED_JOINTS)] if joints else []],
                                            x_scale="jac", bounds=(-limit, limit), max_nfev=100)
                              for camera, board in self.start(samples, correction)]
            if joints and solutions and min(np.sqrt(2 * np.mean(found.fun ** 2)) for found in solutions) < MAX_WRONG_RMS_PX:
                break
        if not solutions:
            raise ValueError("The poses do not determine the camera; record more varied ones")
        solution = min(solutions, key=lambda found: found.cost)
        if joints and np.sqrt(2 * np.mean(solution.fun ** 2)) > MAX_WRONG_RMS_PX:
            raise ValueError("The pictures and the joints do not fit together: did the board or the camera move?")
        camera, board, correction = unpack(solution.x)
        errors = np.zeros(6)
        if joints:
            variance = 2 * solution.cost / (len(solution.fun) - len(solution.x))
            errors[list(CHECKED_JOINTS)] = np.sqrt(np.diag(np.linalg.inv(solution.jac.T @ solution.jac))[12:] * variance)
        return camera, board, correction, errors

    def point_errors(self, samples, camera, board, correction_rad) -> list[float]:
        """Return each sample's largest corner error across the line of sight, metres at the board."""
        return [float((np.linalg.norm(pixels, axis=1) * points[:, 2]).max() / self.k[0, 0]) for pixels, points in zip(
            self.pixel_errors(samples, camera, board, correction_rad),
            self.board_points(samples, camera, board, correction_rad))]

    def solve(self, samples) -> dict:
        """Return the camera's place, the errors of every pose and the check of the joint origins."""
        train = [sample for sample in samples if sample["split"] == "calibration"]
        holdout = [sample for sample in samples if sample["split"] == "holdout"]
        if len(train) < SESSION["training_poses"] or len(holdout) < SESSION["holdout_poses"]:
            raise ValueError(f"Record {SESSION['training_poses']} poses to fit and {SESSION['holdout_poses']} to check")
        arms = [self.arm(sample["joint_positions_rad"], np.zeros(6)) for sample in train]
        turns = [Rotation.from_matrix(arms[0][:3, :3].T @ arm[:3, :3]).as_rotvec() for arm in arms[1:]]
        excitation = np.linalg.svd(turns, compute_uv=False)
        if excitation[1] < SESSION["min_rotation_rad"]:
            raise ValueError("The poses are too alike: turn the gripper about at least two different axes")
        camera, board, zero, _ = self.fit(train, joints=False)
        errors = self.point_errors(samples, camera, board, zero)
        checked = [error for sample, error in zip(samples, errors) if sample["split"] == "holdout"]
        corrected_camera, corrected_board, correction, uncertainty = self.fit(train, joints=True)
        return dict(
            method="hand-eye",
            parent_frame="base_link" if self.fixed else "link6",
            child_frame="camera_color_optical",
            T_reference_camera=camera.tolist(),
            board_pose=dict(parent_frame="link6" if self.fixed else "base_link", T_parent_board=board.tolist()),
            rotation_excitation=excitation.tolist(),
            calibration_samples=len(train),
            heldout_samples=len(holdout),
            residuals=[dict(sample_id=sample["sample_id"], split=sample["split"], point_max_m=error)
                       for sample, error in zip(samples, errors)],
            heldout_max_error_m=max(checked),
            # Whether the checking poses are within the reference; the operator decides whether to apply.
            validation_passed=max(checked) <= SESSION["reference_point_error_m"],
            reference_point_error_m=SESSION["reference_point_error_m"],
            validation_scope="hand_eye_heldout_poses",
            joint_calibration=load("robot")["pose_calibration"]["name"],
            joint_check=dict(
                correction_deg=np.rad2deg(correction).tolist(),
                standard_error_deg=np.rad2deg(uncertainty).tolist(),
                heldout_max_error_m=max(self.point_errors(holdout, corrected_camera, corrected_board, correction)),
            ),
        )


def start_profile(camera, settings) -> dict:
    """Read live SDK parameters for every new calibration session."""
    return dict(
        schema="socialarm-camera-calibration",
        camera_id=settings["camera_id"],
        mount="fixed",
        device_info=dict(getattr(camera, "device_info", {})),
        recorded_at=datetime.now(timezone.utc).isoformat(),
        intrinsics=dict(camera.intrinsics, width=settings["width"], height=settings["height"]),
        distortion=list(camera.distortion),
        intrinsic_source="Orbbec SDK factory color parameters",
        optical_frame="camera_color_optical",
        extrinsics=None,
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
        stable = feedback.update(reader.read())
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
        image_monotonic = stamp + time.monotonic() - time.time()
        if not stable:
            reason, first = "The arm is still moving; let go and wait until it settles", None
            continue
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
        """Return a fresh shared RGB frame, factory intrinsics and capture metadata."""
        image, meta = self.read_frame()
        if not 0 <= time.monotonic() - meta["received_monotonic_s"] <= MAX_IMAGE_AGE_S:
            raise TimeoutError("Calibration requires a fresh shared camera frame")
        intr = dict(meta["calibration"]["rgb"])
        distortion = list(meta["calibration"]["rgb_distortion"])
        rotation = meta.get("rotation_deg", 0)
        if rotation == 180:
            image = np.rot90(image, 2)
            intr["cx"], intr["cy"] = intr["width"] - 1 - intr["cx"], intr["height"] - 1 - intr["cy"]
            distortion[2], distortion[3] = -distortion[2], -distortion[3]
        elif rotation != 0:
            raise ValueError("Unsupported camera rotation")
        signature = (meta["camera_id"], meta.get("device_info"), intr, distortion)
        if self.signature is not None and signature != self.signature:
            raise ValueError("Camera device or parameters changed; start a new calibration session")
        self.signature = signature
        camera = SimpleNamespace(
            intrinsics=intr, distortion=distortion, device_info=meta.get("device_info", {})
        )
        frame = dict(
            rgb=np.ascontiguousarray(image[..., ::-1]),
            frame_index=meta["sequence"],
            color_stamp_us=meta["sdk_timestamp_us"],
        )
        return frame, camera, meta

    def latest(self, last_index):
        """Return a new frame after the given index, or None when no new sample is available."""
        try:
            frame, _, _ = self.read()
        except TimeoutError:
            return None
        return frame if frame["frame_index"] != last_index else None


class CalibrationSession:
    """One operator calibration session of the page: capture, solve, validate and apply."""
    def __init__(self, frames: Callable[[str], Callable[[], tuple]], root=REPO_ROOT, reader=None):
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

    def state(self) -> dict:
        """Return calibration progress, recorded poses and validation results for the web page."""
        cameras = [name for name, camera in load("camera")["cameras"].items() if "mount" in camera]
        if self.output is None:
            return dict(active=False, busy=self.lock.locked(), cameras=cameras)
        return dict(
            active=self.active,
            busy=self.lock.locked(),
            cameras=cameras,
            camera_id=self.camera_id,
            fixed=self.solver.fixed,
            applied=self.applied,
            output=str(self.output),
            result=self.result,
            samples=[dict(sample_id=sample["sample_id"], split=sample["split"]) for sample in self.samples],
            required=dict(training=SESSION["training_poses"], holdout=SESSION["holdout_poses"]),
        )

    def start(self, camera_id: str) -> None:
        """Start calibrating one configured camera from its shared stream; the robot is not commanded."""
        if self.active:
            raise ValueError("End the current calibration session first")
        settings = yaml.safe_load(self.config_path.read_text())["cameras"].get(camera_id, {})
        if "mount" not in settings:
            raise ValueError("Choose a camera of camera.yaml")
        board = load("camera")["board"]
        capture = SharedCalibrationCapture(self.frames(camera_id))
        _, camera, meta = capture.read()
        if meta["camera_id"] != camera_id:
            raise ValueError("Shared camera does not match camera.yaml")
        profile = start_profile(
            camera, dict(settings, width=camera.intrinsics["width"], height=camera.intrinsics["height"])
        )
        if settings["mount"] == "wrist":
            profile.update(mount="wrist", parent_frame="link6",
                           child_frame="camera_color_optical", source="hand_eye")
        profile["board"] = board
        self.camera_id, self.capture = camera_id, capture
        self._prepare(profile, [])
        self.output = record_path(self.root / LOGS_DIR.relative_to(REPO_ROOT) / "calibration" / camera_id)
        self.active = True
        self.persist()

    def _prepare(self, profile: dict, samples: list[dict]) -> None:
        """Set up the solver of a profile's camera with the given samples."""
        self.profile, self.samples, self.result, self.applied = profile, samples, None, False
        self.board = Board(profile["board"])
        intr = profile["intrinsics"]
        self.solver = HandEye(profile["mount"] == "fixed",
                              [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
                              profile["distortion"], self.board)

    @classmethod
    def recorded(cls, directory: Path) -> "CalibrationSession":
        """Return a recorded session, to solve it again with the joint calibration in force now."""
        saved = json.loads((directory / "session.json").read_text())
        session = cls(lambda camera: SimpleNamespace())
        session.camera_id, session.output = saved["profile"]["camera_id"], directory
        session._prepare(saved["profile"], saved["samples"])
        return session

    def persist(self):
        """Save the current session and candidate profile to its runtime record directory."""
        atomic_write_json(cast(Path, self.output) / "session.json", dict(profile=self.profile, samples=self.samples))

    def preview(self):
        """Return the live picture with the detected board corners."""
        if not self.active:
            raise ValueError("Start a calibration session first")
        frame, _, _ = self.capture.read()
        return frame, observe_board(frame["rgb"], self.board)

    def sample(self):
        """Record one settled board picture with its joints: first the poses to fit, then those that check."""
        required = SESSION["training_poses"], SESSION["holdout_poses"]
        if len(self.samples) >= sum(required):
            raise ValueError("All poses are recorded")
        frame, observation, robot = capture_board(self.capture, self.board, self.reader)
        path = cast(Path, self.output) / f"sample-{len(self.samples) + 1:03d}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {path}")
        self.samples.append(dict(
            sample_id=len(self.samples) + 1,
            split="calibration" if len(self.samples) < required[0] else "holdout",
            image=path.name,
            image_stamp_unix_s=frame["color_stamp_us"] / 1e6,
            corners=observation["corners"].tolist(),
            ids=observation["ids"].tolist(),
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
        self.result = self.profile["extrinsics"] = self.solver.solve(self.samples)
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
        calibration = yaml.dump(self.profile, Dumper=CalibrationDumper, sort_keys=False, allow_unicode=True)
        replacement = " " * key.start_mark.column + "calibration:\n"
        replacement += "".join(
            " " * (key.start_mark.column + 2) + line for line in calibration.splitlines(keepends=True)
        )
        temporary = self.config_path.with_name(".camera.yaml.tmp")
        updated = "".join(lines[: key.start_mark.line]) + replacement + "".join(lines[end_line:])
        yaml.safe_load(updated)
        temporary.write_text(updated)
        os.replace(temporary, self.config_path)
        # Readers in this process must see the new calibration, not the cached file.
        load.cache_clear()
        self.applied = True
        self.active = False

    def command(self, data):
        """Called under the session lock by the HTTP layer."""
        action = data.get("action")
        if action == "start":
            self.start(data.get("camera"))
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
        else:
            raise ValueError("Unknown calibration action")


def summary(result: dict) -> str:
    """Return the checked error of a solution and of its joint check in words."""
    check = result["joint_check"]
    joints = ", ".join(f"J{joint + 1} {check['correction_deg'][joint]:+.2f} ± {check['standard_error_deg'][joint]:.2f}"
                       for joint in CHECKED_JOINTS)
    return (f"Largest error in the checking poses: {result['heldout_max_error_m'] * 1000:.1f} mm "
            f"(reference {result['reference_point_error_m'] * 1000:g} mm)\n"
            f"With corrected joint origins: {check['heldout_max_error_m'] * 1000:.1f} mm; corrections in degrees: {joints}")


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
