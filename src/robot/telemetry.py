"""Share the last second of servo feedback and commands with independent readers.

The servo writes one JSON row per tick and publishes the sequence after copying the payload.
The station page reads the newest row. The recorder drains all rows since its last sequence.
Times use host monotonic seconds. Joint readings use rad, rad/s and N·m, jaw readings use m and N.
"""

import ctypes
import json
import mmap
import os
import struct
import time
import uuid
from pathlib import Path

import numpy as np

from src.robot.arm import JOINTS
from src.utils.config import load

SCHEMA = "piperx-infra-servo"
_JSON = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
WINDOW_S = 1.0

# The aligned first word publishes the number of completed rows. The remaining header is immutable.
_HEADER = struct.Struct(f"=8x{len(SCHEMA)}s?32sQQ")  # Schema, simulation, stream, slots, bytes per slot.
_SLOT = struct.Struct("=dQ")  # Publication time and JSON byte count.

# A reader may pause mid-copy. Publishing the head atomically lets it detect a wrap
# without making the servo wait for a reader lock.
_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = (ctypes.c_void_p, ctypes.c_int)
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int)
_store.restype = None
_SEQ_CST = 5  # GCC __ATOMIC_SEQ_CST, ordering the slot copies between observations of the head.


def _head(ring: mmap.mmap) -> int:
    """Get the address of the publication word, including on read-only mappings."""
    return np.frombuffer(ring, dtype=np.uint64, count=1).ctypes.data


# ============================================================================
# Single writer
# ============================================================================

class ServoTelemetry:
    """Keep the last second visible while preparing the next sample in one extra slot."""

    def __init__(self, path: Path, rate_hz: float, *, simulation: bool):
        self.path = Path(path)
        self.simulation = simulation
        self.stream_id = uuid.uuid4().hex
        self.sequence = 0
        self.slots = max(1, round(WINDOW_S * rate_hz)) + 1
        self.stride = 0
        self.temporary = self.path.with_suffix(f".{self.stream_id}.tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _grow(self, size: int) -> None:
        """Build a larger mapping privately. Existing readers can finish with the old inode."""
        stride = 1 << (size - 1).bit_length()
        with self.temporary.open("w+b") as file:
            file.truncate(_HEADER.size + self.slots * stride)
            ring = mmap.mmap(file.fileno(), 0)
        _HEADER.pack_into(ring, 0, SCHEMA.encode(), self.simulation, self.stream_id.encode(), self.slots, stride)
        # Copy only live bytes. A single large detail should not allocate padding in every slot.
        for sequence in range(max(0, self.sequence - self.slots + 1), self.sequence):
            index = sequence % self.slots
            old = _HEADER.size + index * self.stride
            new = _HEADER.size + index * stride
            _, length = _SLOT.unpack_from(self.ring, old)
            used = _SLOT.size + length
            ring[new:new + used] = self.ring[old:old + used]
        self.ring = ring
        self.head = _head(ring)
        self.stride = stride

    def __call__(self, row: dict) -> None:
        """Publish the row only after its slot is complete."""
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
        payload = _JSON.encode(sample).encode()
        size = _SLOT.size + len(payload)
        resized = size > self.stride
        if resized:
            self._grow(size)
        offset = _HEADER.size + self.sequence % self.slots * self.stride
        _SLOT.pack_into(self.ring, offset, time.monotonic(), len(payload))
        self.ring[offset + _SLOT.size:offset + size] = payload
        self.sequence += 1
        _store(self.head, self.sequence, _SEQ_CST)
        if resized:
            os.replace(self.temporary, self.path)


# ============================================================================
# Latest state and incremental history
# ============================================================================

def _snapshot(ring: mmap.mmap, last: tuple[str, int] | None, latest: bool) -> tuple[bool, float, list[bytes]]:
    """Copy the requested slots before decoding. Retry if the writer wrapped onto one during the copy."""
    schema, simulation, stream, slots, stride = _HEADER.unpack_from(ring)
    if schema != SCHEMA.encode() or slots < 2 or len(ring) != _HEADER.size + slots * stride:
        raise ValueError("Expected servo telemetry")
    head = _head(ring)
    after = last[1] + 1 if last is not None and last[0] == stream.decode() else 0
    while True:
        end = _load(head, _SEQ_CST)
        start = max(after, end - (1 if latest else slots - 1))
        published, _ = _SLOT.unpack_from(ring, _HEADER.size + (end - 1) % slots * stride)
        rows = []
        for sequence in range(start, end):
            offset = _HEADER.size + sequence % slots * stride
            _, length = _SLOT.unpack_from(ring, offset)
            offset += _SLOT.size
            rows.append(ring[offset:offset + length])
        if _load(head, _SEQ_CST) - min(start, end - 1) < slots:
            return simulation, published, rows


def read_servo_rows(path: Path, max_age_s: float, last: tuple[str, int] | None,
                    *, latest: bool = False) -> list[dict]:
    """Return the servo rows after `last` (stream, sequence), or one unavailable state.

    A missing or stale file, or one that is not servo telemetry, makes the feedback unavailable.
    """
    try:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as ring:
            simulation, published, rows = _snapshot(ring, last, latest)
        now = time.monotonic()
        if not 0 <= now - published <= max_age_s:
            raise ValueError("Servo telemetry is stale")
        return [dict(row, source="servo", simulation=simulation, available=True, fresh=True,
                     gripper_fresh=True, age_s=now - row["received_monotonic_s"])
                for row in map(json.loads, rows)]
    except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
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
    row = read_history()[0]
    # A running servo can publish a hold on an old encoder reading.
    if row["fresh"] and row["age_s"] > load("robot")["protection"]["feedback_max_age_s"]:
        row.update(fresh=False, gripper_fresh=False, error="Arm feedback is stale")
    return row
