"""Data collection program: teleoperation of the arm, one recorded episode per task marker pair.

    python -m scripts.data_collection.collect --input leader --arm real     follow the hand-moved leader arm
    python -m scripts.data_collection.collect --input quest --arm real      the Quest 3 headset page and controller
    python -m scripts.data_collection.collect --input quest --arm mock      the same on a simulated arm

The program owns the arm while it runs: its control thread lets the input's policy move the arm's control
process (src.robot.control.follow), as a model run does, so a stall of this program holds the arm once the
action runs out. Every command is published for the recorder (`src.robot.telemetry`). A new input is a
`src.robot.arm.Policy`, a session class below with its operator side, and a `run_*` function.

quest: the left grip marks task boundaries.
leader: Enter aligns the arm with the leader by a planned, collision-checked motion and then follows it one to
one; while following, Enter marks task boundaries. `s` and Enter, lost leader feedback or a servo fault ends the
following: the arm holds until Enter aligns it again. A step the collision check refuses only holds the arm until
the leader moves back.

A task marker toggles the recorder (data_collection) by the recorder's own state: it starts an episode of the
task, or closes the open one, which the recorder then saves; an episode the recorder discarded or could not save
is shown when it happens. The recorder refuses a start unless the three camera views and the arm are fresh.
Leaving (Ctrl-C) brakes to rest and keeps the motors enabled. Close an open episode first: it needs the arm's
telemetry, which ends with this program. After a servo fault a leader session resumes with Enter; a Quest session
has no resume and is left and started again.
"""

import argparse
import queue
import select
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from data_collection import client as recorder_client
from src.robot.arm import Action, ActionRejected, Policy
from src.robot.control import following
from src.robot.ik import Chain
from src.robot.motion import ArmMotion, open_arm
from src.teleop.leader import LeaderArm, LeaderLost
from src.teleop.quest import QuestPolicy, QuestTeleop
from src.teleop.vr_server import VRServer
from src.utils.config import load

STATUS_PERIOD_S = 0.1  # Operator status and event handling cadence, seconds.
ERROR_REPORT_S = 1.0  # A failing decision is reported at most this often, seconds.
HINTS = {
    "teleop": "Hold grip to move. Y: home. X: align while looking forward from behind the base.",
    "homing": "Moving home... (B cancels)",
}


class Collection:
    """One teleoperation session: the arm, its policy, the episode markers and the recorder's state."""

    def __init__(self, arm: ArmMotion, policy: Policy, task: str, dataset: str | None = None):
        self.arm, self.policy, self.task, self.dataset = arm, policy, task, dataset
        self.leave = threading.Event()  # Set when the program ends.
        self.message = ""
        self.recording = "recorder not reachable"  # The recorder's state, read from it.
        self._recorder_error: str | None = None  # The recorder's last error that was shown.
        self._reported_s = -ERROR_REPORT_S

    def serve(self) -> None:
        """Do one round of the operator's side; called until Ctrl-C."""
        raise NotImplementedError

    def report(self, error: ActionRejected) -> None:
        """Show why an action was refused; nothing was sent and the control thread keeps running.

        Observed: a home target just past a URDF limit ended the thread without braking.
        """
        if time.monotonic() - self._reported_s >= ERROR_REPORT_S:
            self.message = f"Control decision failed: {type(error).__name__}: {error}"
            print(self.message, flush=True)
            self._reported_s = time.monotonic()

    def run(self) -> None:
        """Let the policy control the arm beside the operator's side until Ctrl-C, then leave the arm at rest."""
        with closing(self.arm), following(self.arm, self.policy, self.leave, self.report):
            try:
                while not self.leave.is_set():
                    self.serve()
            except KeyboardInterrupt:
                print("Leaving teleoperation.", flush=True)

    def notify(self, name: str) -> None:
        """Signal a task marker to the operator: `started`, `ended` or `failed`."""

    def mark_task(self) -> None:
        """Toggle the episode by the recorder's state: close the one it records, which it then saves, or start one.

        The state is the recorder's, not a copy kept here: the station page starts and saves episodes too.
        """
        try:
            closing = recorder_client.status()["recording"]["state"] == "recording"
            reply = recorder_client.stop() if closing else recorder_client.start(self.task, self.dataset)
        except OSError as error:
            self.message = f"Recorder not reachable: {error}"
            self.notify("failed")
            return
        if not reply.get("ok"):
            self.message = f"Recording did not {'stop' if closing else 'start'}: {reply.get('error')}"
            self.notify("failed")
            return
        self.recording = reply["recording"]["state"]
        self.message = f"Episode {'closed, saving' if closing else 'started'}: {self.task}"
        self.notify("ended" if closing else "started")

    def refresh_recorder(self) -> None:
        """Read the recorder's state; show an episode it discarded or could not save when that happens."""
        try:
            recording = recorder_client.status()["recording"]
        except OSError:
            self.recording = "recorder not reachable"
            return
        self.recording = recording["state"]
        if recording["error"] and recording["error"] != self._recorder_error:
            self.message = recording["error"]
            self.notify("failed")
        self._recorder_error = recording["error"]


class LeaderCollection(Collection):
    """Follow the leader arm: waiting for the operator, aligning with the leader, following it until told to stop.

    It is its own policy: the leader's action is sent only while following.
    """

    def __init__(self, arm: ArmMotion, leader: LeaderArm, task: str, dataset: str | None = None):
        super().__init__(arm, self, task, dataset)
        self.leader, self.period_s = leader, leader.period_s
        self.tolerance = float(np.deg2rad(load("teleop")["leader"]["align_tolerance_deg"]))
        self.phase = "waiting"
        self.stopping = threading.Event()  # The operator asked to end the following; the control thread does it.
        self.message = "Press Enter to align with the leader arm and follow it."
        self._shown = ""
        self.markers = queue.SimpleQueue()

    def run(self) -> None:
        """Keep HTTP requests off the terminal thread that receives Stop."""
        with ThreadPoolExecutor(max_workers=1) as worker:
            recorder = worker.submit(self.recorder_loop)
            recorder.add_done_callback(lambda _: self.leave.set())
            super().run()
            recorder.result()

    def recorder_loop(self) -> None:
        """Serialize the operator's markers and poll status between them."""
        while not self.leave.is_set():
            try:
                self.markers.get(timeout=STATUS_PERIOD_S)
            except queue.Empty:
                self.refresh_recorder()
            else:
                self.mark_task()

    def serve(self) -> None:
        """Print a new message and act on Enter, or on `s` and Enter."""
        if self.message != self._shown:
            self._shown = self.message
            print(self._shown, flush=True)
        if select.select([sys.stdin], [], [], STATUS_PERIOD_S)[0]:
            line = sys.stdin.readline()
            if not line:
                # A closed terminal reads as endless empty lines, which must not count as Enter.
                raise SystemExit("The terminal closed; leaving the arm.")
            if line.strip() == "s":
                self.stopping.set()
            else:
                self.enter()

    def enter(self) -> None:
        """Act on the operator's Enter: align and follow, or mark a task boundary while following."""
        if self.phase == "waiting":
            self.message, self.phase = "Aligning with the leader arm; keep it still.", "resuming"
        elif self.phase == "following":
            self.markers.put(self.task)

    def act(self, state: dict, now_s: float) -> Action | None:
        """Advance the alignment or return the leader's action; a stop, a lost leader or a fault holds the arm."""
        if self.stopping.is_set():
            self.stopping.clear()
            if self.phase != "waiting":
                self.phase, self.message = "waiting", "Stopped. The arm holds; press Enter to align and follow again."
                self.arm.stop()
        if self.phase == "waiting":
            return None
        try:
            action = self.leader.act(state, now_s)
            if self.phase == "resuming":
                self.arm.resume()
                self.phase = "aligning"
                return None
            if state["fault"] is not None:
                raise ActionRejected(state["fault"])
            if self.phase == "following":
                return action
            pose = action.joints_rad[0]
            if float(np.max(np.abs(pose - np.asarray(state["measured_rad"])))) > self.tolerance:
                self.arm.move_joints(pose, "free", lambda: self.leave.is_set() or self.stopping.is_set())
            else:
                self.phase, self.message = "following", "Following. Enter: task start / end. s + Enter: stop. Ctrl-C: leave."
        except (LeaderLost, ActionRejected) as error:
            self.phase = "waiting"
            self.message = f"{error}. The arm holds; press Enter to align and follow again."
            self.arm.stop()
        return None


class QuestCollection(Collection):
    """Quest 3 teleoperation: button events and the status sent to the headset."""

    HAPTICS = {"started": (0.7, 150), "ended": (0.7, 80), "failed": (1.0, 300)}
    policy: QuestPolicy

    def __init__(self, arm: ArmMotion, policy: QuestPolicy, task: str, *, simulation: bool, dataset: str | None = None):
        super().__init__(arm, policy, task, dataset)
        self.simulation = simulation

    def notify(self, name: str) -> None:
        """Vibrate the left controller on a task marker."""
        self.policy.vr.haptic("left", *self.HAPTICS[name])

    def serve(self) -> None:
        """Handle the button events and publish the status to the headset."""
        while not self.policy.events.empty():
            self.handle(self.policy.events.get_nowait())
        self.refresh_recorder()
        self.policy.vr.publish(self.status())
        time.sleep(STATUS_PERIOD_S)

    def handle(self, name: str) -> None:
        """Act on one button event beside the control thread."""
        if name == "home_reached":
            self.message = "Home reached."
            self.policy.vr.haptic("right", 0.4, 60)
        elif name == "home_cancelled":
            self.message = "Homing cancelled."
        elif name == "left_grip":
            self.mark_task()

    def status(self) -> dict:
        """Return the status message the headset page shows."""
        teleop, step, row = self.policy.teleop, self.policy.step, self.arm.row
        phase = "homing" if teleop.homing else "teleop"
        measured = np.asarray(row["measured_rad"])
        hint = (
            HINTS[phase]
            if teleop.frame_calibrated or phase == "homing"
            else teleop.calibration_message
        )
        if phase == "homing":
            hint = f"Moving home... {np.rad2deg(teleop.home_remaining_rad(measured)):.0f} deg left (B cancels)"
        base, gripper = teleop.mapper.frames_in_vr(teleop.flange_rotation(measured))
        opening = row["command_gripper_m"]
        return dict(
            type="status",
            simulation=self.simulation,
            phase=phase,
            title=phase.capitalize(),
            hint=hint,
            task=self.task,
            task_open=self.recording == "recording",
            recording=self.recording,
            message=self.message,
            gripper_mm=row["measured_gripper_m"] * 1e3,
            gripper_command_mm=opening * 1e3,
            gripper_closed=bool(opening <= teleop.settings["gripper"]["close_m"]),
            gripper_hold=teleop.gripper_hold,
            grasp_mode=teleop.grasp.mode,
            grasp_message=teleop.grasp.message,
            advancing=teleop.advancing,
            posture_transition=teleop.grasp.path is not None,
            tracking=bool(step and step.tracking),
            deadman=bool(step and step.deadman),
            ik_ok=bool(step is None or step.ik_ok),
            ik_message="" if teleop.ik_ok else teleop.ik_failure_reason,
            ik_ms=teleop.ik_solve_s * 1e3,
            robot_frame_q=base,
            gripper_frame_q=gripper,
            frame_calibrated=teleop.frame_calibrated,
            calibration_message=teleop.calibration_message,
            input_message=teleop.input_message,
            needs_release=teleop.needs_release,
            hold=row["hold"],
            joints_deg=np.rad2deg(measured).tolist(),
            command_deg=np.rad2deg(row["command_rad"]).tolist(),
        )


def run_quest(backend: str, task: str, dataset: str | None) -> None:
    """Run one Quest 3 session until Ctrl-C."""
    settings = load("teleop")
    home = np.deg2rad(np.asarray(settings["home"]["joints_deg"], float))
    # A simulated arm starts away from home so that homing is visible.
    arm = open_arm("teleop", backend, home - np.deg2rad([0.0, 20.0, 0.0, 0.0, 0.0, 0.0]), settings["gripper"]["open_m"])
    teleop = QuestTeleop(settings, Chain.station(), 1 / settings["rate_hz"], arm.max_speed, arm.max_acceleration)
    vr = VRServer(
        settings["headset"]["host"] if backend == "real" else "127.0.0.1",
        load("ports")["quest_page"],
        Path(settings["headset"]["tls_directory"]).expanduser(),
    )
    vr.start()
    print(f"Headset page: {vr.url}  (arm: {backend})", flush=True)
    try:
        session = QuestCollection(arm, QuestPolicy(teleop, vr), task, simulation=backend != "real", dataset=dataset)
        session.run()
    finally:
        vr.stop()


def run_leader(backend: str, task: str, dataset: str | None) -> None:
    """Run one leader-arm session until Ctrl-C; the leader is read from its CAN interface."""
    from src.robot.dual_feedback import DualFeedback

    settings = load("teleop")
    feedback = DualFeedback(settings["leader"]["timeout_s"])
    arm = open_arm("teleop", backend, np.deg2rad(settings["home"]["joints_deg"]), settings["gripper"]["open_m"])
    try:
        LeaderCollection(arm, LeaderArm(feedback.read_leader, arm.joint_limits, arm.gripper_max_m), task, dataset).run()
    finally:
        feedback.close()


def main() -> None:
    """Run one teleoperation session until Ctrl-C."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", choices=("leader", "quest"), required=True)
    parser.add_argument("--arm", choices=("mock", "real"), required=True)
    parser.add_argument(
        "--task", default="teleoperation", help="task text stored with every recorded episode"
    )
    parser.add_argument("--dataset", help="recording name under datasets/original; defaults to the arm type")
    args = parser.parse_args()
    backend = "real" if args.arm == "real" else "sim"
    (run_leader if args.input == "leader" else run_quest)(backend, args.task, args.dataset)


if __name__ == "__main__":
    main()
