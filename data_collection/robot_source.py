"""Hand the recorder the arm's measured feedback and commands, without any motion interface.

Reads the rows `src.robot.telemetry` publishes after every servo tick: each row is returned once, so no sample
is lost while the reader polls at least once per second. Every row carries `simulation`, whether the servo
drives the simulated arm. Feedback is SI (rad, rad/s, N m, m, N) on the host monotonic clock.
"""

import json
import time
from pathlib import Path

from src.robot.telemetry import SCHEMA
from src.utils.config import load


def read_servo_rows(path: Path, max_age_s: float, last: tuple[str, int] | None) -> list[dict]:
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
        return [dict(row, source="servo", simulation=raw["simulation"], available=True, fresh=True,
                     gripper_fresh=True, age_s=now - row["received_monotonic_s"])
                for row in raw["rows"] if last is None or last[0] != stream or row["sequence"] > last[1]]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [dict(available=False, fresh=False, error=str(exc), source="servo")]


class RobotSource:
    """Return each new servo row once."""

    def __init__(self) -> None:
        self.path = Path(load("robot")["servo"]["telemetry_path"])
        self.max_age_s = load("robot")["protection"]["feedback_max_age_s"]
        self.last: tuple[str, int] | None = None

    def __call__(self) -> list[dict]:
        """Return the rows that arrived since the last call, or one unavailable state."""
        states = read_servo_rows(self.path, self.max_age_s, self.last)
        if states and states[-1]["fresh"]:
            self.last = (states[-1]["command"]["stream_id"], states[-1]["sequence"])
        return states


def read_state() -> dict:
    """Return the latest state of the configured source, for display and calibration."""
    states = RobotSource()()
    return (
        states[-1]
        if states
        else dict(available=False, fresh=False, error="No servo row published", source="servo")
    )
