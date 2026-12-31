"""Publish the servo's rows for the recorder: one atomic file holding the most recent rows.

Input: the dictionaries `src.robot.servo.Servo` records each tick, plus optional details of the program
that supplies the targets. Output: `piperx-infra-servo` JSON at the configured path, rewritten every
tick with the rows of the last second, so a reader polling slower than the servo still sees every row.
Each row is serialized once when it arrives; a tick joins the stored bytes instead of encoding
the whole window again (at 200 Hz re-serializing the window took 1 ms of the 5 ms period).
Feedback is SI (rad, rad/s, N m, m, N); times are host monotonic seconds.
"""

import json
import os
import time
import uuid
from collections import deque
from pathlib import Path

from src.robot.arm import JOINTS
from src.utils.config import load

SCHEMA = "piperx-infra-servo"
_JSON = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
WINDOW_S = 1.0  # Rows kept in the file; a reader must poll at least this often to see every row.


class ServoTelemetry:
    """Turn servo rows into recorder samples and commands and keep the recent ones in one file."""

    def __init__(self, path: Path, rate_hz: float, *, simulation: bool):
        self.path = Path(path)
        self.simulation = simulation
        self.stream_id = uuid.uuid4().hex
        self.sequence = 0
        self.rows: deque[bytes] = deque(maxlen=max(1, round(WINDOW_S * rate_hz)))
        # Named by process: two control processes (a real and a simulated arm) must not share the temporary file.
        self.temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, row: dict) -> None:
        """Append one servo row and rewrite the file."""
        command = dict(
            monotonic_s=row["t_s"],
            sequence=self.sequence,
            stream_id=self.stream_id,
            source=row["source"],
            hold=row["hold"],
            joint_positions_rad=row["command_rad"],
            gripper_opening_m=row["command_gripper_m"],
            gripper_force_n=row["command_gripper_force_n"],
            target_joint_positions_rad=row["target_rad"],
            target_gripper_opening_m=row["target_gripper_m"],
            joint_velocities_rad_s=row["velocity_rad_s"],
            **(row["details"] or {}),
        )
        sample = dict(
            sequence=self.sequence,
            received_monotonic_s=row["feedback_stamp_s"],
            joint_names=JOINTS,
            joint_positions_rad=row["measured_rad"],
            joint_velocities_rad_s=row["measured_velocity_rad_s"],
            joint_efforts_nm=row["measured_effort_nm"],
            gripper_opening_m=row["measured_gripper_m"],
            gripper_force_n=row["measured_gripper_force_n"],
            gripper_enabled=row["gripper_enabled"],
            tracking_error_rad=row["tracking_error_rad"],
            fault=row["fault"],
            command=command,
        )
        self.rows.append(_JSON.encode(sample).encode())
        self.sequence += 1
        header = _JSON.encode(dict(schema=SCHEMA, simulation=self.simulation, stream_id=self.stream_id,
                                   published_monotonic_s=time.monotonic()))
        with self.temporary.open("wb") as snapshot:
            snapshot.write((header[:-1] + ',"rows":[').encode())
            snapshot.write(b",".join(self.rows))
            snapshot.write(b"]}")
        os.replace(self.temporary, self.path)


def read_servo_rows(path: Path, max_age_s: float, last: tuple[str, int] | None,
                    *, latest: bool = False) -> list[dict]:
    """Return the servo rows after `last` (stream, sequence), or one unavailable state.

    A missing or stale file, or one that is not servo telemetry, makes the feedback unavailable.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["schema"] != SCHEMA:
            raise ValueError("Expected servo telemetry")
        now = time.monotonic()
        if not 0 <= now - raw["published_monotonic_s"] <= max_age_s:
            raise ValueError("Servo telemetry is stale")
        stream = raw["stream_id"]
        rows = raw["rows"][-1:] if latest else raw["rows"]
        return [dict(row, source="servo", simulation=raw["simulation"], available=True, fresh=True,
                     gripper_fresh=True, age_s=now - row["received_monotonic_s"])
                for row in rows if last is None or last[0] != stream or row["sequence"] > last[1]]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [dict(available=False, fresh=False, error=str(exc), source="servo")]


def read_history(last: tuple[str, int] | None = None) -> list[dict]:
    """Start at the latest tick or read every tick after the supplied (stream ID, sequence)."""
    robot = load("robot")
    rows = read_servo_rows(Path(robot["servo"]["telemetry_path"]), robot["protection"]["feedback_max_age_s"],
                           last, latest=last is None)
    if last is None and not rows:
        return [dict(available=False, fresh=False, error="No servo row published", source="servo")]
    return rows


def read_state() -> dict:
    """Return the latest measured state and its command for display and calibration."""
    return read_history()[0]
