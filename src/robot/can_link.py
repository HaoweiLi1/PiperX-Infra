"""One writer per CAN interface, and the arm connection status from the interface and the arm feedback.

Input: the CAN interface named in config/robot.yaml (can.arm), read from the kernel's sysfs and
procfs files, the backend (real or sim) and the freshness of the joint feedback. Output: whether the
adapter exists and is up, the receive rate in frames per second, how many sockets of other programs are
attached to the interface, and one status for the page. Reads files only; opens no socket and sends
nothing on the bus.

Run as ``python -m src.robot.can_link`` it exits non-zero with the operator message unless that
interface exists and is up; with ``--exclusive`` also when another program is attached to it. It is a
check for the operator; the arm driver (src.robot.agx_arm) takes the writer lock and refuses a shared
interface itself.
"""

import argparse
import fcntl
import threading
import time
from pathlib import Path
from typing import IO

from src.utils.config import load
from src.utils.paths import RUNTIME_DIR

SYS_NET = Path("/sys/class/net")
# The kernel lists every CAN socket's receive filters here, one file per filter kind.
PROC_CAN = Path("/proc/net/can")
# A powered PiPER-X broadcasts its feedback at about 2300 frames/s (measured 2026-10-14);
# well below that the bus is treated as silent.
MIN_ARM_RX_FPS = load("robot")["can_link"]["min_arm_rx_fps"]
# Shorter polls reuse the last rate so that several open pages do not measure noise.
RATE_WINDOW_S = load("robot")["can_link"]["rate_window_s"]

MESSAGES = {
    "no_adapter": "CAN adapter {interface} not found; plug in the USB-CAN adapter",
    "can_down": "{interface} is down; configure it with install/setup.sh can {interface} 1000000",
    "checking": "Measuring CAN traffic on {interface}",
    "arm_silent": "{interface} is up but the arm sends nothing; check the arm power and the CAN cable",
    "connected": "Arm connected; its feedback is fresh",
    "no_feedback": "Arm is on the bus but gives no fresh feedback",
    "on_bus": "Arm is on the bus; this program drives a simulated arm",
}


class CanLink:
    """Receive-rate meter of one CAN interface; keeps the last counter sample between polls."""

    def __init__(self, interface, root=SYS_NET, clock=time.monotonic):
        """Meter the interface under the sysfs network root; clock supplies monotonic seconds."""
        self.interface = interface
        self.path = Path(root) / interface
        self.clock = clock
        self.lock = threading.Lock()
        self.sample: tuple[float, int] | None = None
        self.rx_fps: float | None = None

    def state(self) -> dict:
        """Return interface, present, up and rx_fps; rx_fps is None until two samples exist."""
        if not self.path.exists():
            with self.lock:
                self.sample = None
                self.rx_fps = None
            return dict(interface=self.interface, present=False, up=False, rx_fps=None)
        up = (self.path / "operstate").read_text().strip() == "up"
        rx_packets = int((self.path / "statistics/rx_packets").read_text())
        now = self.clock()
        with self.lock:
            if self.sample is None or rx_packets < self.sample[1]:
                self.sample = (now, rx_packets)
            elif now - self.sample[0] >= RATE_WINDOW_S:
                self.rx_fps = (rx_packets - self.sample[1]) / (now - self.sample[0])
                self.sample = (now, rx_packets)
            rx_fps = self.rx_fps
        return dict(interface=self.interface, present=True, up=up, rx_fps=rx_fps)


def attached_sockets(interface: str, root: Path | None = None) -> int:
    """Return how many receive filters of open CAN sockets are bound to the interface.

    A driver or SDK that holds the interface open has at least one, also while it sends nothing, so a
    non-zero count before this program connects means another program can command the arm.
    """
    count = 0
    for listing in sorted((PROC_CAN if root is None else Path(root)).glob("rcvlist_*")):
        for line in listing.read_text().splitlines():
            fields = line.split()
            # Entry rows start with the device name; an empty list reads "(can0: no entry)".
            count += bool(fields) and fields[0] == interface
    return count


def claim_can(interface: str) -> IO[str]:
    """Take the single-writer lock of one CAN interface for this process; raise when another holds it."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    lock = (RUNTIME_DIR / f"{interface}.writer.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Another program is writing to {interface}") from None
    return lock


def require_exclusive(interface: str, root: Path | None = None) -> None:
    """Raise RuntimeError when another program is attached to the CAN interface."""
    count = attached_sockets(interface, root)
    if count:
        raise RuntimeError(
            f"Another program is attached to {interface} ({count} open CAN receive filter(s)); stop the "
            "other arm driver or teleoperation program first: one writer per CAN interface"
        )


def arm_connection(link, backend, feedback_fresh) -> dict:
    """Return the link state with a status key and an operator message.

    Statuses: no_adapter, can_down, checking, arm_silent, connected (real arm with fresh
    feedback), no_feedback (real arm without it) and on_bus (simulated arm).
    """
    if not link["present"]:
        status = "no_adapter"
    elif not link["up"]:
        status = "can_down"
    elif link["rx_fps"] is None:
        status = "checking"
    elif link["rx_fps"] < MIN_ARM_RX_FPS:
        status = "arm_silent"
    elif backend == "real":
        status = "connected" if feedback_fresh else "no_feedback"
    else:
        status = "on_bus"
    message = MESSAGES[status].format(interface=link["interface"])
    return dict(link, status=status, message=message)


def main() -> None:
    """Exit non-zero with the operator message unless the configured CAN interface is usable.

    Usable means present and up; with --exclusive also without a socket of another program attached.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclusive", action="store_true",
                        help="also refuse while another program has the interface open")
    args = parser.parse_args()
    interface = load("robot")["can"]["arm"]
    link = arm_connection(CanLink(interface).state(), None, False)
    if link["status"] in ("no_adapter", "can_down"):
        raise SystemExit(link["message"])
    if args.exclusive:
        try:
            require_exclusive(interface)
        except RuntimeError as error:
            raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
