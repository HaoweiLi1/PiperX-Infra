"""Reserve recording paths with Singapore month/day/hour/minute names, without overwriting data."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path


def record_path(directory: Path, suffix: str = "", now: datetime | None = None) -> Path:
    """Create and return a new MMDD_HHMM directory, or an empty file when suffix is supplied.

    Same-minute collisions append _2, _3, and so on. Measurement timestamps are unaffected.
    """
    zone = timezone(timedelta(hours=8), "Asia/Singapore")
    stamp = (now or datetime.now(zone)).astimezone(zone).strftime("%m%d_%H%M")
    directory.mkdir(parents=True, exist_ok=True)
    sequence = 1
    while True:
        name = stamp if sequence == 1 else f"{stamp}_{sequence}"
        path = directory / (name + suffix)
        try:
            if suffix:
                path.touch(exist_ok=False)
            else:
                path.mkdir()
        except FileExistsError:
            sequence += 1
            continue
        return path
