"""Publish the servo's rows for the recorder: one atomic file holding the most recent rows.

Input: the dictionaries `src.robot.servo.Servo` records each tick, plus optional details of the program
that supplies the targets. Output: `socialarm-servo` JSON at the configured path, rewritten every
tick with the rows of the last second, so a reader polling slower than the servo still sees every row.
Each row is serialized once when it arrives; a tick joins the stored text, so the cost per tick does not grow
with the window (at 200 Hz re-serializing the window took 1 ms of the 5 ms period).
Feedback is SI (rad, rad/s, N m, m, N); times are host monotonic seconds.
"""

from collections import deque
import json
import os
from pathlib import Path
import time
import uuid

from src.utils.robot_model import JOINTS

SCHEMA = "socialarm-servo"
WINDOW_S = 1.0  # Rows kept in the file; a reader must poll at least this often to see every row.


class ServoTelemetry:
    """Turn servo rows into recorder samples and commands and keep the recent ones in one file."""

    def __init__(self, path: Path, rate_hz: float, *, simulation: bool):
        self.path = Path(path)
        self.simulation = simulation
        self.stream_id = uuid.uuid4().hex
        self.sequence = 0
        self.rows: deque[str] = deque(maxlen=max(1, round(WINDOW_S * rate_hz)))  # JSON text of each row
        self.details: dict = {}  # Set by the program: flags of its controller stored with each command.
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
            **self.details,
        )
        self.rows.append(json.dumps(
            dict(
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
                command=command,
            ),
            allow_nan=False,
        ))
        self.sequence += 1
        header = json.dumps(dict(schema=SCHEMA, simulation=self.simulation, stream_id=self.stream_id,
                                 published_monotonic_s=time.monotonic()))
        self.temporary.write_text(header[:-1] + ', "rows": [' + ", ".join(self.rows) + "]}", encoding="utf-8")
        os.replace(self.temporary, self.path)
