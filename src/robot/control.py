"""Run one arm's servo loop in its own process, so that the program using the arm cannot delay a tick.

In one process with a program that plans (inverse kinematics, TOPP-RA, collision checks), planning held the Python
interpreter and stretched a control tick to 109 ms on the real arm. `src.robot.motion.ArmMotion` starts this
program as `python -m src.robot.control COMMANDS_FD ROWS_FD` from the repository root, sends a `ControlSpec` and then
commands over the first pipe, and receives every row over the second. Two threads move the pipe traffic,
so the loop never waits for the program. `ArmLink` is the program's side: it starts the process, sends the
commands and keeps the latest row; `src.robot.motion.ArmMotion` (planned step motions) builds on it, and
teleoperation and policies stream targets through it.

Commands are dicts with a `kind` and an `id`. One with an id gets the reply `{"reply": id, "refusal": reason or
None}` after the tick that applied it, so the row before the reply already shows its effect; without one
(a streamed action) nothing is replied.
- `act` with `action` (src.robot.arm.Action), the one way to move the arm. A planned action is followed exactly, one
  waypoint per tick. It is refused while the servo has a fault, when the command moved since planning, or when the
  measured joints are farther than `start_tolerance_rad` from its start (`START_REFUSAL`; the program sees
  `StartDrifted` and may continue from the measured joints). Any other action replaces the current one; the servo
  moves toward it within its limits and holds once it runs out, so a program that stalls holds the arm. While a
  planned action runs, others are refused. One that moves only the jaws is refused while the gripper reports
  itself disabled.
- `stop`: the jaws keep their current command, and a running planned action brakes to
  rest along its own waypoints with the servo's hold deceleration, so it stops as soon as any hold does but
  stays on the checked path (dropping the trajectory left the path by 3-5 mm of TCP in simulation).
- `resume`: clear a fault and continue from the measured joints; refused while feedback is stale.
- `leave` (no reply): brake to rest along the running trajectory and stop sending (src.robot.servo). A closed
  command pipe (the program ended) does the same.

Rows: the servo row (src.robot.servo.Servo.step) plus `plan` (the id of the last planned action), `plan_state`
(running, done, stopped, or why the motion was refused or ended), `fault` and `velocity_rad_s` (the command's
velocity). The last message is `{"left": True}` after leaving or `{"stopped": reason}` when
the loop ended on an error (the arm holds its last command); a start-up refusal ends the process before
its first row, with nothing sent to the arm. Units: radians, metres, newtons; seconds on the host monotonic
clock, which both processes share.
"""

import math
import multiprocessing
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from src.robot.arm import Action, ActionRejected, Arm, Policy, check_action
from src.robot.model import joint_position_limits, station_model
from src.robot.servo import Pacer, Servo
from src.robot.telemetry import ServoTelemetry
from src.utils.config import load
from src.utils.paths import REPO_ROOT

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
        self.gripper_enabled = True  # As the last tick's feedback reported it.
        self.trajectory: np.ndarray | None = None  # Waypoints of the running planned action, one per tick.
        self.index = 0
        self.stopping = False
        self.plan: int | None = None
        self.plan_state = "done"
        self.gripper_goal = servo.gripper_command
        self.measured: np.ndarray | None = None  # Joints of the last tick's feedback.
        self.replies: list[dict] = []  # Replies for the commands of this tick.
        servo.watch_collisions(station_model())
        self.rest()

    def rest(self) -> None:
        """Keep the joints where they are and the jaws at their goal, until the next action."""
        self.servo.set_action(Action(None, np.array([self.gripper_goal]), self.servo.source, self.servo.clock(),
                                     math.inf))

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
            if float(np.max(np.abs(self.measured - action.joints_rad[0]))) > start_tolerance_rad:
                return START_REFUSAL
            self.trajectory = action.joints_rad
            self.index, self.stopping, self.plan, self.plan_state = 0, False, number, "running"
            servo.source = action.source
            return None
        if action.joints_rad is None and not self.gripper_enabled:
            return "The gripper reports itself disabled"
        servo.set_action(action)
        if action.gripper_m is not None:
            self.gripper_goal = float(action.gripper_m[-1])
        if action.details is not None and self.telemetry is not None:
            self.telemetry.details = action.details
        return None

    def handle(self, message: dict) -> None:
        """Apply one command of the program; its reply goes out after the next tick."""
        kind, refusal = message["kind"], None
        servo = self.servo
        if kind == "act":
            refusal = self.act(message["action"], message["id"], message.get("start_tolerance_rad"))
            if message["id"] is None:
                return
        elif kind == "stop":
            self.stop()
        elif kind == "resume":
            try:
                servo.resume()
            except RuntimeError as error:  # Stale feedback: the arm keeps holding.
                refusal = str(error)
            else:
                if self.trajectory is not None:
                    self.trajectory, self.plan_state = None, "stopped"
                servo.watch_collisions(station_model())
                self.gripper_goal = servo.gripper_command
                self.rest()
        else:
            raise ValueError(f"Unknown control command {kind}")
        self.replies.append(dict(reply=message["id"], refusal=refusal))

    def stop(self) -> None:
        """Keep the jaws at their command, drop the current action and brake a running planned one to rest
        along its waypoints."""
        self.gripper_goal = self.servo.gripper_command
        if self.trajectory is None:
            self.rest()
        if self.trajectory is None or self.stopping:
            return
        self.stopping = True
        if self.index == 0:  # No sample of it has been sent.
            self.trajectory, self.plan_state = None, "stopped"
            self.rest()
            return
        brake = brake_along(self.trajectory, self.index - 1, self.servo.velocity, self.servo.period_s,
                            self.servo.max_acceleration)
        if brake is None:
            return  # The planned samples come to rest sooner; they are followed to their end.
        if len(brake) == 0:
            self.trajectory, self.plan_state = None, "stopped"
            self.rest()
        else:
            self.trajectory, self.index = brake, 0

    def tick(self) -> dict:
        """Send the next planned waypoint, or let the servo follow the current action; return the servo row with
        the control state."""
        servo = self.servo
        if self.trajectory is not None:
            servo.set_action(Action(self.trajectory[self.index][None], np.array([self.gripper_goal]), servo.source,
                                    servo.clock(), 2 * servo.period_s, planned=True))
        row = servo.step()
        self.measured, self.gripper_enabled = np.asarray(row["measured_rad"]), row["gripper_enabled"] is not False
        if self.trajectory is not None:
            if row["hold"] is not None:
                # The servo refused the sample: stale feedback, a tracking fault or a collision.
                self.trajectory, self.plan_state = None, row["hold"]
                self.rest()
            elif self.index + 1 < len(self.trajectory):
                self.index += 1
            else:
                self.trajectory, self.plan_state = None, "stopped" if self.stopping else "done"
                self.rest()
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
        self.changed = threading.Condition()  # Guards the command pipe, the replies and `stopped`.
        self.replies: dict[int, str | None] = {}
        self.sequence = 0
        self.stopped: str | None = None  # Why the control process ended; nothing moves after it.
        self.row: dict | None = None  # The latest row of the control process.

    def start(self) -> None:
        """Start the control process and wait for its first row; RuntimeError when the arm did not start."""
        commands, self.commands = multiprocessing.Pipe(duplex=False)
        self.rows, rows = multiprocessing.Pipe(duplex=False)
        ends = (commands.fileno(), rows.fileno())
        self.process = subprocess.Popen([sys.executable, "-m", "src.robot.control", *map(str, ends)],
                                        cwd=REPO_ROOT, pass_fds=ends)
        commands.close()
        rows.close()
        self.commands.send(self.spec)
        try:
            self.row = self.rows.recv()
        except EOFError:
            raise RuntimeError(f"The arm did not start (control process exit code {self.process.wait()}); "
                               "its error is logged above") from None
        self.receiver = threading.Thread(target=self._receive, name="arm-rows", daemon=True)
        self.receiver.start()

    def close(self) -> None:
        """Leave the arm: the control process brakes it to rest and ends."""
        with self.changed:
            if self.stopped is None:
                self.commands.send(dict(kind="leave"))
        self.process.wait()
        self.receiver.join()

    def _receive(self) -> None:
        """Keep the latest row and the replies until the control process ends."""
        while self.stopped is None:
            try:
                message = self.rows.recv()
            except EOFError:
                message = dict(stopped=f"The arm control process ended with exit code {self.process.wait()}")
            with self.changed:
                if "reply" in message:
                    self.replies[message["reply"]] = message["refusal"]
                elif "t_s" in message:
                    self.row = message
                elif "left" in message:
                    self.stopped = "The arm control has been closed"
                else:
                    self.stopped = message["stopped"]
                self.changed.notify_all()

    def require_running(self) -> None:
        """ValueError once the control process has ended."""
        if self.stopped is not None:
            raise ValueError(self.stopped)

    def request(self, kind: str, **fields) -> int:
        """Send one command and wait until the control process applied it; return its number.

        ValueError names a refusal, or why the control process ended; StartDrifted for `START_REFUSAL`.
        """
        with self.changed:
            self.require_running()
            self.sequence += 1
            number = self.sequence
            self.commands.send(dict(fields, kind=kind, id=number))
            self.changed.wait_for(lambda: number in self.replies or self.stopped is not None)
            self.require_running()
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
        with self.changed:
            self.require_running()
            self.commands.send(dict(kind="act", id=None, action=action))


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
    """Run the policy beside inference or operator input. Surface worker failures before releasing the arm."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        control = worker.submit(follow, link, policy, leave, on_error)
        control.add_done_callback(lambda _: leave.set())
        try:
            yield
        finally:
            leave.set()
            control.result()


def serve(spec: ControlSpec, commands: Connection, rows: Connection) -> None:
    """Build the arm and its servo, tick until told to leave, and send every row and reply."""
    incoming: queue.SimpleQueue = queue.SimpleQueue()
    outgoing: queue.SimpleQueue = queue.SimpleQueue()

    def receive() -> None:
        """Queue the program's commands; a closed pipe means the program ended and the arm is left."""
        while True:
            try:
                message = commands.recv()
            except EOFError:
                message = dict(kind="leave")
            incoming.put(message)
            if message["kind"] == "leave":
                return

    def send() -> None:
        """Send the queued rows and replies until the last message."""
        while True:
            message = outgoing.get()
            try:
                rows.send(message)
            except BrokenPipeError:
                return  # The program ended; the closed command pipe makes the loop leave.
            if "left" in message or "stopped" in message:
                return

    # A refusal at start-up (another CAN writer, teaching mode, stale feedback) raises here before anything
    # is sent to the arm; the program sees the process end before its first row.
    telemetry = None if spec.telemetry_path is None else ServoTelemetry(
        spec.telemetry_path, load("robot")["servo"]["rate_hz"], simulation=spec.simulation)
    servo = Servo(spec.arm(), telemetry or (lambda row: None), source=spec.source)
    servo.start()
    control = Control(servo, telemetry)
    sender = threading.Thread(target=send, name="control-rows", daemon=True)
    sender.start()
    threading.Thread(target=receive, name="control-commands", daemon=True).start()
    pacer = Pacer(servo.period_s)
    leaving = False
    try:
        while not leaving or control.trajectory is not None:
            while not leaving:
                try:
                    message = incoming.get_nowait()
                except queue.Empty:
                    break
                if message["kind"] == "leave":
                    leaving = True
                    control.stop()
                else:
                    control.handle(message)
            outgoing.put(control.tick())
            for reply in control.replies:
                outgoing.put(reply)
            control.replies.clear()
            pacer.wait()
        servo.finish()
        outgoing.put(dict(left=True))
    except Exception as error:
        # Observed in one process: an exception in a tick ended the loop silently. The arm holds its last
        # command (verified after an abnormal exit on the real arm); the program is told why.
        outgoing.put(dict(stopped=f"The arm control loop stopped: {type(error).__name__}: {error}"))
        raise
    finally:
        sender.join(1.0)


def main() -> None:
    """Entry of the control process: the two pipe descriptors as arguments, then the spec as the first command."""
    # A Ctrl-C or a service stop reaches the program too; the arm is left when the program says so or ends,
    # which closes the command pipe, so that the motion brakes along its path.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    commands, rows = Connection(int(sys.argv[1]), writable=False), Connection(int(sys.argv[2]), readable=False)
    serve(commands.recv(), commands, rows)


if __name__ == "__main__":
    main()
