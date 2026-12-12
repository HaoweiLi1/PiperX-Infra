"""First runs of the servo on an arm: hold the measured pose, or move one joint and measure its lag.

    python -m src.robot.arm_check hold --arm mock [--seconds 10] [--abort]
    python -m src.robot.arm_check step --arm mock --joint 1 [--delta-deg 5] [--speed-deg-s 15]
    python -m src.robot.arm_check hold --arm real --confirm-clear

Input: the arm (the station arm on the configured CAN interface, or a simulated one at the teleoperation
home pose), a hold time in seconds, or a joint number 1-6 with a displacement in degrees and a speed in
degrees/second. Output: `report.json` and the servo rows `rows.jsonl` in a new folder under
`logs/arm_check/`: tick period, feedback gaps and the largest difference between command and measured
joints while holding; for a step also the lag in seconds (the time shift that best aligns the measured
joint with the command), the largest tracking error and the settling time after the command stops. `hold` enables
the motors at the measured pose and commands exactly that pose; `step` moves one joint out and back.
`--abort` ends `hold` without the servo's exit sequence, to observe the arm after a program dies. The
servo's own limits, collision check and holds apply throughout; a hold or a tracking fault ends the run.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from src.robot.arm import MockArm, waypoint
from src.robot.collision import station_model
from src.robot.motion import station_arm
from src.robot.servo import Pacer, Servo
from src.utils.config import load
from src.utils.jsonio import atomic_write_json
from src.utils.paths import LOGS_DIR
from src.utils.recording import record_path

SETTLE_S = 0.6  # The command rests this long after each ramp before the next begins, seconds.
SETTLED_RAD = float(np.deg2rad(0.1))  # The measured joint counts as settled this close to the command.
MAX_LAG_S = 0.5  # Largest time shift tried when aligning the measured joint with the command, seconds.
LAG_STEP_S = 0.001  # Resolution of that time shift, seconds.


def lag(times: np.ndarray, command: np.ndarray, measured: np.ndarray) -> float:
    """Return the time shift, seconds, by which the command best matches the measured joint.

    The shift with the smallest squared difference over the whole run; a first-order follower gives
    about its time constant.
    """
    shifts = np.arange(0.0, MAX_LAG_S, LAG_STEP_S)
    errors = [np.mean((np.interp(times - shift, times, command) - measured) ** 2) for shift in shifts]
    return float(shifts[int(np.argmin(errors))])


def open_servo(arm_kind: str) -> tuple[Servo, list[dict]]:
    """Return a started servo on the station arm or a simulated arm, and the list its rows go to."""
    rows: list[dict] = []
    if arm_kind == "real":
        servo = Servo(station_arm()(), rows.append, source="check")
    else:
        teleop = load("teleop")
        home = np.deg2rad(np.asarray(teleop["home"]["joints_deg"], float))
        servo = Servo(MockArm(home, teleop["gripper"]["open_m"]), rows.append, source="check")
    servo.start()
    servo.watch_collisions(station_model())
    return servo, rows


def run_ticks(servo: Servo, joints_at, duration_s: float) -> None:
    """Tick the servo at its rate for duration_s, targeting joints_at(seconds since the start)."""
    start = servo.clock()
    pacer = Pacer(servo.period_s, servo.clock, servo.sleep)
    while servo.clock() - start < duration_s:
        now = servo.clock()
        servo.set_action(waypoint(joints_at(now - start), servo.gripper_command, "check", now, 2 * servo.period_s))
        row = servo.step()
        if servo.fault is not None:
            raise RuntimeError(f"The servo stopped the run: {servo.fault}")
        if row["hold"] is not None:
            raise RuntimeError(f"The servo held instead of following the check: {row['hold']}")
        pacer.wait()


def timing(rows: list[dict]) -> dict:
    """Return the tick period and feedback age statistics of the rows, milliseconds."""
    ticks = np.diff([row["t_s"] for row in rows]) * 1000
    ages = np.array([row["t_s"] - row["feedback_stamp_s"] for row in rows]) * 1000
    return dict(ticks=len(rows), tick_period_ms=dict(median=float(np.median(ticks)), max=float(ticks.max())),
                feedback_age_ms=dict(median=float(np.median(ages)), max=float(ages.max())))


def hold(servo: Servo, rows: list[dict], seconds: float) -> dict:
    """Command the pose the servo started at for `seconds`; report how far the measured joints stay from it."""
    pose = servo.command.copy()
    run_ticks(servo, lambda elapsed_s: pose, seconds)
    error = np.abs(np.array([row["command_rad"] for row in rows]) - [row["measured_rad"] for row in rows])
    return dict(kind="hold", seconds=seconds, pose_rad=pose.tolist(), **timing(rows),
                max_error_deg=np.rad2deg(error.max(axis=0)).tolist())


def step(servo: Servo, rows: list[dict], joint: int, delta_rad: float, speed_rad_s: float) -> dict:
    """Move joint (1-6) by delta_rad and back at speed_rad_s; report its lag and tracking error.

    ValueError before any motion when the excursion leaves the joint limits or exceeds the servo speed.
    """
    index = joint - 1
    start = servo.command.copy()
    low, high = servo.joint_limits[index]
    if not low <= start[index] + delta_rad <= high:
        raise ValueError(f"Joint {joint} would leave its limits; choose a smaller or opposite displacement")
    if not 0 < speed_rad_s <= servo.max_speed:
        raise ValueError(f"The speed must be positive and at most {np.rad2deg(servo.max_speed):g} deg/s")
    ramp_s = abs(delta_rad) / speed_rad_s

    def joints_at(elapsed_s: float) -> np.ndarray:
        """Return the ramp out, a rest, the ramp back and a rest."""
        out = min(elapsed_s, ramp_s)
        back = min(max(elapsed_s - ramp_s - SETTLE_S, 0.0), ramp_s)
        joints = start.copy()
        joints[index] += np.sign(delta_rad) * speed_rad_s * (out - back)
        return joints

    run_ticks(servo, joints_at, 2 * (ramp_s + SETTLE_S))
    times = np.array([row["t_s"] for row in rows])
    command = np.array([row["command_rad"][index] for row in rows])
    measured = np.array([row["measured_rad"][index] for row in rows])
    last_motion = int(np.flatnonzero(np.abs(np.diff(command)) > 1e-9)[-1]) + 1
    settled = np.flatnonzero(np.abs(command[last_motion:] - measured[last_motion:]) <= SETTLED_RAD)
    return dict(kind="step", joint=joint, delta_deg=float(np.rad2deg(delta_rad)),
                speed_deg_s=float(np.rad2deg(speed_rad_s)), **timing(rows),
                lag_s=lag(times, command, measured),
                max_error_deg=float(np.rad2deg(np.abs(command - measured).max())),
                settle_s=float(times[last_motion + settled[0]] - times[last_motion]) if settled.size else None,
                end_error_deg=float(np.rad2deg(abs(command[-1] - measured[-1]))))


def write_report(directory: Path, report: dict, rows: list[dict]) -> None:
    """Write the report and one JSON line per servo row into directory."""
    atomic_write_json(directory / "report.json", report)
    with (directory / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def main(argv=None) -> None:
    """Run one check and write its report; the real arm needs the operator's confirmation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("hold", "step"))
    parser.add_argument("--arm", choices=("mock", "real"), required=True)
    parser.add_argument("--confirm-clear", action="store_true",
                        help="the operator confirmed the workspace is clear and the E-stop is in reach")
    parser.add_argument("--seconds", type=float, default=10.0, help="hold time, seconds")
    parser.add_argument("--abort", action="store_true",
                        help="hold only: end the process without the servo's exit sequence")
    parser.add_argument("--joint", type=int, choices=range(1, 7), help="step: joint number")
    parser.add_argument("--delta-deg", type=float, default=8.0, help="step: displacement, degrees")
    parser.add_argument("--speed-deg-s", type=float, default=15.0, help="step: ramp speed, degrees/second")
    parser.add_argument("--output", type=Path, help="report folder (default: a new folder in logs/arm_check)")
    args = parser.parse_args(argv)
    if args.arm == "real" and not args.confirm_clear:
        parser.error("--arm real needs --confirm-clear")
    if args.check == "step" and args.joint is None:
        parser.error("step needs --joint")
    if args.abort and args.check != "hold":
        parser.error("--abort belongs to hold")
    servo, rows = open_servo(args.arm)
    directory = args.output or record_path(LOGS_DIR / "arm_check")
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        if args.check == "hold":
            report = hold(servo, rows, args.seconds)
        else:
            report = step(servo, rows, args.joint, float(np.deg2rad(args.delta_deg)),
                          float(np.deg2rad(args.speed_deg_s)))
        report.update(arm=args.arm, started_unix_s=started, aborted=args.abort)
        write_report(directory, report, rows)
        print(json.dumps(report, indent=1))
        print(f"Report: {directory}", flush=True)
        if args.abort:
            # The abnormal exit under observation: no braking sequence, no exit state, no further command.
            os._exit(1)
    finally:
        # Also after a refused or faulted run: brake to rest and stop sending; the motors stay enabled.
        servo.finish()


if __name__ == "__main__":
    main()
