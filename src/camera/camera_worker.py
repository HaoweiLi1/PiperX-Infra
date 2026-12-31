#!/usr/bin/env python3
"""The one capture process of one configured camera; no models, calibration solver or robot.

Input: --camera, a key of config/camera.yaml and config/camera_serials.yaml. Output: RGB pictures and optional
registered uint16 depth in the shared cache under the camera's exclusive lock.
Run as a station unit (scripts/station.sh start cameras); any number of processes read the cache.
"""

import argparse
import fcntl
import signal
import threading
import time
from pathlib import Path

import numpy as np

from src.camera import camera
from src.camera.camera import CameraStopped, lock_path, publish_shared
from src.utils.config import load
from src.utils.paths import REPO_ROOT


def invalidate(settings: dict, reason: str) -> None:
    """Make the camera's cached picture unavailable while it is stopped or reconnecting."""
    publish_shared(np.empty(0), dict(ok=False, sequence=0, received_monotonic_s=time.monotonic(), error=reason),
                   Path(settings["cache"]))


def capture(settings: dict, stop, run_camera=camera.run) -> None:
    """Reopen a camera that stopped; give up after max_failed_opens opens that published nothing."""
    limits = load("camera")["capture"]
    failures = 0
    while not stop.is_set():
        try:
            run_camera(settings, stop)
            return
        except CameraStopped as exc:
            failures = 1 if exc.published else failures + 1
            invalidate(settings, str(exc))
            print(f"{settings['camera_id']}: {exc}; reopening ({failures}/{limits['max_failed_opens']})",
                  flush=True)
            if failures >= limits["max_failed_opens"]:
                raise
            stop.wait(limits["reopen_delay_s"])


def check_settings(settings: dict) -> None:
    """Check the stream settings of a camera and resolve its SDK path."""
    if settings["rotation_deg"] not in (0, 180):
        raise ValueError("rotation_deg must be 0 or 180")
    if min(settings["width"], settings["height"], settings["fps"]) <= 0:
        raise ValueError("Camera width, height and rate must be positive")
    if settings["sdk_path"]:
        settings["sdk_path"] = str((REPO_ROOT / Path(settings["sdk_path"]).expanduser()).resolve())


def main():
    """Parse process arguments and run the explicitly selected operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", required=True, help="key of the camera in config/camera.yaml")
    args = parser.parse_args()
    settings = dict(load("camera")["cameras"][args.camera])
    settings["device_serial"] = load("camera_serials")[args.camera]
    check_settings(settings)
    lock_file = lock_path(args.camera)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"The {args.camera} camera worker is already running")
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        reason = "The camera worker stopped; inspect its output"
        try:
            capture(settings, stop)
        except CameraStopped as exc:
            reason = str(exc)
            raise
        finally:
            # Invalidate the shared cache immediately on stop/error.
            invalidate(settings, reason)


if __name__ == "__main__":
    main()
