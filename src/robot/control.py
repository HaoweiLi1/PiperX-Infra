"""Run one arm's servo loop in its own process, so that the program using the arm cannot delay a tick.

In one process with a program that plans (inverse kinematics, TOPP-RA, collision checks), planning held the Python
interpreter and stretched a control tick to 109 ms on the real arm. `src.robot.motion.ArmMotion` starts this
program as `python -m src.robot.control FD`. A command pipe carries the specification and actions.
The control process atomically replaces one private snapshot in shared memory. The application reads it on
demand. Only the recorder needs every tick. Each numbered request gets a separate reply after the snapshot
reflects its effect. Neither publication nor shutdown needs a running reader.

- `act` with `action` (src.robot.arm.Action), the one way to move the arm. A planned action is followed exactly, one
  waypoint per tick. It is refused while the servo has a fault, when the command moved since planning, or when the
  measured joints are farther than `start_tolerance_rad` from its start (`START_REFUSAL`; the program sees
  `StartDrifted` and may continue from the measured joints). Any other action replaces the current one; the servo
  moves toward it within its limits and holds once it runs out, so a program that stalls holds the arm. While a
  planned action runs, others are refused. A request that commands the jaws is refused while the gripper
  reports itself disabled. Streamed actions have no reply and use the servo tick feedback.
- `stop`: the jaws keep their current command, and a running planned action brakes to
  rest along its own waypoints with the servo's hold deceleration, so it stops as soon as any hold does but
  stays on the checked path (dropping the trajectory left the path by 3-5 mm of TCP in simulation).
- `resume`: clear a fault and continue from the measured joints; refused while feedback is stale.
- None or a closed connection brakes the running trajectory and stops sending.

Rows: the servo row (src.robot.servo.Servo.step) plus `plan` (the id of the last planned action), `plan_state`
(running, done, stopped, or why the motion was refused or ended), `fault` and `velocity_rad_s` (the command's
velocity). A separate exit reason names why the process stopped. A start-up refusal ends
the process before its first row, with nothing sent to the arm. Units are radians, metres, newtons and seconds
on the host monotonic clock shared by both processes.
"""

import math
import multiprocessing
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection, wait
from pathlib import Path

import numpy as np

from src.robot.arm import Action, ActionRejected, Arm, Policy, check_action
from src.robot.model import joint_position_limits, station_model
from src.robot.servo import Pacer, Servo, StaleFeedback
from src.robot.telemetry import ServoTelemetry
from src.utils.config import load
from src.utils.paths import REPO_ROOT, SHARED_MEMORY_DIR

# The braking ramp starts at the shortest one the acceleration limit allows and grows by this factor until
# its samples, which follow the path's curvature, also stay inside the limit.
BRAKE_GROWTH = 1.25
BRAKE_ATTEMPTS = 40
START_REFUSAL = "The measured joints differ from the held command; the motion did not start"


class StartDrifted(ActionRejected):
    """The control process refused a motion because the arm has left its start (`START_REFUSAL`)."""


@dataclass(frozen=True)
class ControlSpec:
    """What the control process builds: the arm (a picklable factory called there), the source and the record."""

    arm: Callable[[], Arm]
    source: str  # Of the rows before the first action (src.robot.arm.SOURCES).
    telemetry_path: Path | None  # Servo rows for the recorder (src.robot.telemetry); None writes none.
    simulation: bool


def brake_along(samples: np.ndarray, index: int, velocity: np.ndarray, period_s: float,
                max_acceleration: float) -> np.ndarray | None:
    """Return the per-tick samples that bring the motion along `samples` from `index` to rest.

    The command holds samples[index] and moves at velocity (rad/s). Progress per tick falls linearly from
    one sample to none and positions between samples are interpolated, so every braking sample lies on the
    path that was checked. The ramp is lengthened until no joint changes speed faster than max_acceleration
    (rad/s²). Empty when the command is at rest; None when the remaining samples come to rest sooner.
    """
    speed = float(np.max(np.abs(velocity)))
    if speed == 0.0:
        return np.empty((0, samples.shape[1]))
    ticks = max(2, math.ceil(speed / (max_acceleration * period_s)))
    for _ in range(BRAKE_ATTEMPTS):
        progress = index + np.cumsum(1.0 - np.arange(1, ticks + 1) / ticks)
        if progress[-1] >= len(samples) - 1:
            return None
        lower = np.floor(progress).astype(int)
        share = (progress - lower)[:, None]
        positions = samples[lower] * (1.0 - share) + samples[lower + 1] * share
        velocities = np.diff(np.vstack([samples[index], positions]), axis=0) / period_s
        if np.max(np.abs(np.diff(np.vstack([velocity, velocities]), axis=0))) / period_s <= max_acceleration:
            return positions
        ticks = math.ceil(ticks * BRAKE_GROWTH)
    return None


class Control:
    """The actions of one servo, ticked by the control process."""

    def __init__(self, servo: Servo, telemetry: ServoTelemetry | None):
        self.servo, self.telemetry = servo, telemetry
        self.index = 0
        self.stopping = False
        self.plan: int | None = None
        self.plan_state = "done"
        self.gripper_goal = servo.gripper_command
        servo.watch_collisions(station_model())

    @property
    def trajectory(self) -> np.ndarray | None:
        """The active plan belongs to the servo. Control advances its index and handles interruptions."""
        action = self.servo.action
        return action.joints_rad if action is not None and action.planned else None

    def act(self, action: Action, number: int | None, start_tolerance_rad: float | None) -> str | None:
        """Start an action; return why it is refused, or None."""
        servo = self.servo
        if self.trajectory is not None:
            return "A planned motion is running"
        if action.planned:
            assert action.joints_rad is not None
            if servo.fault is not None:
                return servo.fault
            if not np.allclose(action.joints_rad[0], servo.command, atol=1e-6):
                return "The arm command changed since this motion was planned"
            if float(np.max(np.abs(servo.feedback.joints_rad - action.joints_rad[0]))) > start_tolerance_rad:
                return START_REFUSAL
            servo.set_action(action)
            self.index, self.stopping, self.plan, self.plan_state = 0, False, number, "running"
            return None
        if number is not None and action.gripper_m is not None and servo.feedback.gripper_enabled is False:
            return "The gripper reports itself disabled"
        servo.set_action(action)
        if action.gripper_m is not None:
            self.gripper_goal = float(action.gripper_m[-1])
        if action.details is not None and self.telemetry is not None:
            self.telemetry.details = action.details
        return None

    def handle(self, message: dict) -> str | None:
        """Apply a command and return its refusal reason, if any."""
        kind = message["kind"]
        if kind == "act":
            return self.act(message["action"], message["id"], message.get("start_tolerance_rad"))
        if kind == "stop":
            self.stop()
        elif kind == "resume":
            try:
                self.servo.resume()
            except StaleFeedback as error:
                return str(error)
            if self.plan_state == "running":
                self.plan_state = "stopped"
            self.servo.watch_collisions(station_model())
            self.gripper_goal = self.servo.gripper_command
        else:
            raise ValueError(f"Unknown control command {kind}")
        return None

    def stop(self) -> None:
        """Keep the jaws at their command, drop the current action and brake a running planned one to rest
        along its waypoints."""
        servo = self.servo
        self.gripper_goal = servo.gripper_command
        path = self.trajectory
        if path is None:
            servo.action = None
            return
        if self.stopping:
            return
        self.stopping = True
        if self.index:
            brake = brake_along(path, self.index - 1, servo.velocity, servo.period_s, servo.max_acceleration)
            if brake is None:
                return  # The original path comes to rest sooner.
            if len(brake):
                servo.set_action(replace(servo.action, joints_rad=brake))
                self.index = 0
                return
        self.plan_state = "stopped"
        servo.action = None

    def tick(self) -> dict:
        """Advance one tick and report the plan's progress with the servo row."""
        servo = self.servo
        path = self.trajectory
        row = servo.step(plan_index=self.index, opening_m=self.gripper_goal)
        if path is not None:
            self.index += 1
            if row["hold"] is not None or self.index == len(path):
                self.plan_state = row["hold"] or ("stopped" if self.stopping else "done")
                servo.action = None
        return dict(row, plan=self.plan, plan_state=self.plan_state, fault=servo.fault,
                    velocity_rad_s=servo.velocity.tolist())


class ArmLink:
    """The program's side of one arm's control process: start it, send commands, keep its latest row.

    The limits the program needs (servo period and speed limits, URDF joint limits, gripper range) are
    read from the same configuration the control process uses.
    """

    def __init__(self, spec: ControlSpec):
        robot = load("robot")
        self.spec = spec
        self.period_s = 1 / robot["servo"]["rate_hz"]
        self.max_speed = math.radians(robot["limits"]["max_joint_speed_deg_s"])
        self.max_acceleration = math.radians(robot["limits"]["max_joint_acceleration_deg_s2"])
        self.joint_limits = np.array(joint_position_limits())
        self.gripper_max_m = robot["gripper"]["max_opening_m"]
        self.sending = threading.Lock()
        self.changed = threading.Condition()
        self.replies: dict[int, str | None] = {}
        self.sequence = 0
        self.stopped: str | None = None
        self._row: dict | None = None
        self.snapshot: Path | None = None

    @property
    def row(self) -> dict | None:
        """Read only the latest tick. The last snapshot stays available after close."""
        with self.changed:
            if self.stopped is None and self.snapshot is not None:
                return pickle.loads(self.snapshot.read_bytes())
            return self._row

    def start(self) -> None:
        """Start the control process and wait for its first row; RuntimeError when the arm did not start."""
        with ExitStack() as resources:
            directory = tempfile.mkdtemp(prefix="arm-", dir=SHARED_MEMORY_DIR)
            resources.callback(shutil.rmtree, directory)
            self.snapshot = Path(directory) / "row"
            self.ready = os.eventfd(0)
            resources.callback(os.close, self.ready)
            self.connection, child = multiprocessing.Pipe()
            resources.enter_context(self.connection)
            with child:
                fd = child.fileno()
                self.process = subprocess.Popen([sys.executable, "-m", "src.robot.control", str(fd)],
                                                cwd=REPO_ROOT, pass_fds=(fd, self.ready))
            self.connection.send((self.spec, self.snapshot, self.ready))
            self.receiver = threading.Thread(target=self._receive, name="arm-replies", daemon=True)
            self.receiver.start()
            self.resources = resources.pop_all()
        with self.changed:
            self.changed.wait_for(lambda: self.snapshot.exists() or self.stopped is not None)
        if self.row is None:
            self.close()
            raise RuntimeError(f"The arm did not start: {self.stopped}")

    def close(self) -> None:
        """Close the command pipe and wait for the arm to brake."""
        with self.sending:
            if self.connection.closed:
                return
            try:
                if self.stopped is None:
                    self.connection.send(None)
            finally:
                self.receiver.join()
                self.resources.close()

    def _receive(self) -> None:
        """Collect numbered replies and the exit reason, never a stream of rows."""
        batch = 0
        while True:
            ready = wait([self.connection, self.ready])
            if self.ready in ready:
                os.eventfd_read(self.ready)
            ended = self.connection in ready
            if ended:
                code = self.process.wait()
            with self.changed:
                while (reply := self.snapshot.with_name(str(batch))).exists():
                    self.replies.update(pickle.loads(reply.read_bytes()))
                    reply.unlink()
                    batch += 1
                if ended:
                    if self.snapshot.exists():
                        self._row = self.row
                    end = self.snapshot.with_name("end")
                    self.stopped = (end.read_text() if end.exists()
                                    else f"The arm control process ended with exit code {code}")
                self.changed.notify_all()
                if ended:
                    return

    def require_running(self) -> None:
        """ValueError once the control process has ended."""
        if self.stopped is not None:
            raise ValueError(self.stopped)

    def request(self, kind: str, **fields) -> int:
        """Send one command and wait until the control process applied it; return its number.

        ValueError names a refusal, or why the control process ended; StartDrifted for `START_REFUSAL`.
        """
        with self.sending:
            self.require_running()
            self.sequence += 1
            number = self.sequence
            self.connection.send(dict(fields, kind=kind, id=number))
        with self.changed:
            self.changed.wait_for(lambda: number in self.replies or self.stopped is not None)
            # A final tick can acknowledge the request just before the receiver observes shutdown.
            if number not in self.replies:
                raise ValueError(self.stopped)
            refusal = self.replies.pop(number)
        if refusal is not None:
            raise (StartDrifted if refusal == START_REFUSAL else ActionRejected)(refusal)
        return number

    def act(self, action: Action) -> None:
        """Send an action the arm follows until it runs out or another replaces it; returns at once.

        ValueError, before anything is sent, for a waypoint outside the joint or jaw limits, for a planned action,
        or once the control process has ended. Planned actions go through src.robot.motion.ArmMotion.execute,
        which gives their start tolerance and waits for them.
        """
        check_action(action, self.joint_limits, self.gripper_max_m)
        if action.planned:
            # Without a start tolerance the control process ended on a TypeError.
            raise ValueError("A planned action is run by ArmMotion.execute, not streamed")
        with self.sending:
            self.require_running()
            self.connection.send(dict(kind="act", id=None, action=action))


def follow(link: ArmLink, policy: Policy, leave: threading.Event,
           on_error: Callable[[ActionRejected], None] | None = None) -> None:
    """Let the policy control the arm until `leave` is set.

    Only an explicit action rejection is recoverable. A dead process or broken policy ends the session.
    """
    pacer = Pacer(policy.period_s)
    while not leave.is_set():
        link.require_running()
        try:
            action = policy.act(link.row, time.monotonic())
            if action is not None:
                link.act(action)
        except ActionRejected as error:
            if on_error is None:
                raise
            on_error(error)
        pacer.wait()


@contextmanager
def following(link: ArmLink, policy: Policy, leave: threading.Event,
              on_error: Callable[[ActionRejected], None] | None = None):
    """Run the policy beside operator input. Surface worker failures before releasing the arm."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        control = worker.submit(follow, link, policy, leave, on_error)
        control.add_done_callback(lambda _: leave.set())
        try:
            yield
        finally:
            leave.set()
            control.result()


def serve(spec: ControlSpec, snapshot: Path, ready: int, connection: Connection) -> None:
    """Tick until the command pipe closes. Publish complete snapshots before their replies."""
    incoming = deque()
    temporary = snapshot.with_name("writing")
    disconnected = False

    def publish(path: Path, value) -> None:
        temporary.write_bytes(pickle.dumps(value))
        temporary.replace(path)

    def receive() -> None:
        """A large or incomplete command must never block a servo tick."""
        nonlocal disconnected
        try:
            for command in iter(connection.recv, None):
                incoming.append(command)
        except (EOFError, ConnectionResetError):
            disconnected = True
        finally:
            # A truncated command raises OSError. Brake and clean up, but let the error surface.
            disconnected = disconnected or sys.exception() is not None
            incoming.append(None)

    # A refusal at start-up (another CAN writer, teaching mode, stale feedback) raises here before anything
    # is sent to the arm; the program sees the process end before its first row.
    telemetry = None if spec.telemetry_path is None else ServoTelemetry(
        spec.telemetry_path, load("robot")["servo"]["rate_hz"], simulation=spec.simulation)
    servo = Servo(spec.arm(), telemetry or (lambda row: None), source=spec.source)
    servo.start()
    control = Control(servo, telemetry)
    threading.Thread(target=receive, name="control-commands", daemon=True).start()
    pacer = Pacer(servo.period_s)
    leaving = False
    first = True
    batch = 0
    try:
        while not leaving or control.trajectory is not None:
            replies = {}
            while incoming:
                message = incoming.popleft()
                if message is None:
                    leaving = True
                    control.stop()
                    break
                refusal = control.handle(message)
                if message["id"] is not None:
                    replies[message["id"]] = refusal
            publish(snapshot, control.tick())
            if replies:
                publish(snapshot.with_name(str(batch)), replies)
                batch += 1
            if first or replies:
                # A counter coalesces wakeups even when the application stops reading.
                os.eventfd_write(ready, 1)
                first = False
            pacer.wait()
        servo.finish()
    finally:
        error = sys.exception()
        if disconnected:
            shutil.rmtree(snapshot.parent)
        else:
            reason = ("The arm control has been closed" if error is None
                      else f"The arm control loop stopped: {type(error).__name__}: {error}")
            snapshot.with_name("end").write_text(reason)


def main() -> None:
    """Receive the arm specification on the connection inherited from the application."""
    # The application handles Ctrl-C. If it exits, the connection closes and the arm brakes on its path.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with Connection(int(sys.argv[1])) as connection:
        serve(*connection.recv(), connection)


if __name__ == "__main__":
    main()
