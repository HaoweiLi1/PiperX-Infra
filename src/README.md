# Robot control and sensing

[Hardware](../docs/Hardware.md) · [Recording](../data_collection/README.md) · [Model protocol](../bench/README.md#policy-protocol)

Every input implements `Policy.act` and produces an `Action`. The control process owns the arm.
Camera workers publish independently. Recording and inference build observations from the same
camera caches and measured feedback. Importing a module starts no device or service.

## Interfaces

| Interface | Responsibility |
| --- | --- |
| [Arm](robot/arm.py) | Read an `ArmState` and send joint angles, total jaw opening and grip force |
| [Policy](robot/arm.py) | Define a decision period and return an action or no update |
| [Action](robot/arm.py) | Carry joint and jaw waypoints, timing, source and optional controller details |
| [ArmLink](robot/control.py) | Exchange actions, requests and measured state with the servo process |
| [ArmMotion](robot/motion.py) | Plan and execute checked paths through the same link |
| [CameraViews](camera/cameras.py) | Produce the RGB and measured-state fields shared by the recorder and policy |

Joint angles use radians, speeds rad/s, torques N·m, distances metres and forces newtons.
Host timestamps use monotonic seconds. A pose in `base_link` uses XYZ and an xyzw quaternion.

### Control loop

`open_arm(source, backend, start_rad, opening_m)` selects the simulated or physical backend.
[MockArm](robot/arm.py) tracks commands with first-order lag. [AgxArm](robot/agx_arm.py)
claims the configured CAN interface, reads feedback, enables at the measured pose and uses
MOVE J. Only `robot/` sends commands. A CAN interface has one writer.

[follow](robot/control.py) calls the policy on its own clock. The [servo](robot/servo.py) runs
in a separate process at 200 Hz. Each streamed action replaces the previous one. Waypoint
`i` is due at `start_s + i * period_s`. The model's rate sets this timeline. Interpolation
starts at the command active at observation time. Speed and acceleration carry across predictions.

A missing joint or jaw target leaves that channel unchanged. An action with a disabled gripper
cannot continue a combined motion. The servo distinguishes the requested target, command sent
and measured feedback. A moving waypoint may include velocity. A stationary target decelerates
to rest. Expiration holds the arm. Late servo cycles never trigger a burst of catch-up commands.

The latest state lives in a private shared-memory snapshot. Numbered requests for plans,
standalone gripper commands, Stop and Resume have separate replies. The process publishes
the resulting state before the reply and uses Linux `eventfd` for notifications. Streaming
actions use servo feedback directly. The application may report `ActionRejected` through
`on_error`. Other policy errors propagate.

### Holds and recovery

- Stop brakes along the checked waypoints and retains the grip. Closing the application
  connection also brakes a running plan. The physical driver leaves motors enabled on exit.
- Resume clears a latched fault and resumes from measured joints with fresh feedback.
  A persistent driver fault latches again. Ordinary planning does not clear faults.
- A driver-reported stall or collision resets the joint command to the first valid feedback
  and zeroes command velocity. This retracts the outstanding host target. A motionless encoder
  that continues reporting fresh samples without a fault can still receive a full target
  within the tracking tolerance.
- [Control limits](../README.md#control-limits) and [robot.yaml](../config/robot.yaml) describe
  the common limits. The MuJoCo scene contains the arm, gripper and table. People, supports,
  cameras and held objects are outside the collision model. A software hold retains power.

### Inputs

| Source | Entry | Operation |
| --- | --- | --- |
| Leader | [leader.py](teleop/leader.py) | Enter starts alignment and resumes from measured feedback. After Stop, wait for another Enter. |
| Quest 3 | [quest.py](teleop/quest.py) | Grip drives the mapped target. Release freezes it. Y starts Home, B or loss of the right controller cancels it. |
| Model | [model.py](policy/model.py) | A local model or WebSocket client supplies timed predictions. A latched fault ends the session. |

[teleop.yaml](../config/teleop.yaml) holds the 50 Hz decision rate, controller mapping, IK settings,
grasp controls, headset connection and leader alignment. Quest Home restarts from the held command
on each decision while held. It accumulates no motion during a hold. Restart the Quest session after
a latched fault. [dual_feedback.py](robot/dual_feedback.py) can read both buses passively.
Recording uses servo telemetry.

## Planning and kinematics

[Planner](robot/planner.py) solves PTP joint moves and LIN tool paths, checks collisions and
uses TOPP-RA to sample the path at the servo rate. Joint profiles apply to every move.
TCP profiles also apply to straight lines and paths. The `free` and `object` profiles scale
velocity and acceleration. A positive blend radius permits overlapping adjacent steps within
that radius. Blends are checked again. Zero-radius steps and the end of a batch stop at rest.

`ArmMotion.execute` sends the checked plan. The servo consumes one sample per tick and refuses
other motions during execution. A plan starts at the held command. If the measured start drifts
outside tolerance, the caller receives `StartDrifted` and can replan from feedback. Stop waits
for braking to finish. A completed trajectory, estimated contact and confirmed receipt are
separate observations.

[StationModel](robot/model.py) builds MuJoCo geometry from the vendor URDF and
[measured table](../config/tabletop.yaml). The base participates in self-contact checks.
Adjacent links and opposing fingertips are excluded. The servo can back out of contact when
the step does not deepen penetration. [Chain.station](robot/ik.py) uses the same TCP transform
for forward kinematics, the Jacobian and inverse kinematics.

## Feedback and cameras

[ServoTelemetry](robot/telemetry.py) publishes a one-second ring at `servo.telemetry_path`.
A single writer fills a spare slot and publishes the new sequence with `libatomic.so.1`.
Readers operate independently. The page and calibration use `read_state()`. The recorder uses
`read_history(last)` with a stream ID and sequence. See the [saved history](../data_collection/README.md#sensor-history).

Each [camera worker](camera/camera_worker.py) opens its device by serial number and owns one
four-slot cache on tmpfs. Each [slot](camera/camera.py) contains capture metadata, BGR
and optional registered depth. An open file retains the complete pair across slot reuse.
Preview, calibration and inference open the latest slot. The recorder can request the first
fresh successor by stream and publication sequence.
The [SDK indices](../data_collection/README.md#capture-and-persistence)
identify the source RGB and depth frames independently. Each worker publishes an error on stream failure
and reopens the camera according to [camera.yaml](../config/camera.yaml).

`CameraViews` converts cached BGR to RGB and resizes colour to the configured recording width.
Depth retains its native dimensions. `rendered_views()` renders the measured mock pose from two
fixed cameras and one wrist camera. These virtual camera poses are illustrative.

## Calibration

For setup and validation, follow the [hardware guide](../docs/Hardware.md#4-calibrate-and-verify).
The printed 4 × 3 ChArUco board measures 88 × 66 mm. Regenerate it with
`python -m src.camera.board` after changing the board settings. For fixed-camera hand-eye
capture, position the board about 0.3–0.55 m away. The page reports the largest held-out corner
error alongside a 5 mm reference. The operator decides whether to apply the result.

`T_parent_child` maps coordinates from the child to the parent in metres. The parent of a fixed
camera is `base_link`, and the wrist camera uses `link6`. Touch calibration estimates the board
pose from the probe points. Wrist rotation during verification helps reveal a probe length error.
Image residuals alone cannot establish absolute 3D accuracy. Replay a saved session with
`python -m src.camera.calibration logs/calibration/<camera>/<session>`. Add `--apply` to write it.

### Encoder mapping

The kinematic model adds the configured joint offsets to encoder angles. Commands and recordings
retain raw readings. The recorder captures the active offsets and TCP transform with each episode.
Camera calibration leaves joint zero offsets and taught positions unchanged.

The [J4 measurements](../docs/MEASUREMENTS.md#encoder-and-table-geometry) indicate roughly 10°
of possible offset error and a fingertip height discrepancy of about 3 cm. The existing 50 mm
table tolerance offers limited protection. The station retains its measured table, READY pose
and configured mapping.

## Diagnostics

Run from the checkout root in the `piperx-infra` environment.

```bash
python -m src.robot.arm_check hold --arm mock
python -m src.robot.arm_check step --arm mock --joint 1
python -m pytest tests/test_infra.py
```

The hold check measures cycle time and tracking error. The step check measures response lag,
peak tracking error and settling time. Reports go to `logs/arm_check/`. Physical checks require
`--confirm-clear` and can move the arm. See [CAN setup](../docs/Hardware.md#2-check-can-and-storage).

[config.load](utils/config.py) caches settings by file name. Treat loaded values as read-only.
[paths.py](utils/paths.py) defines locations for configuration, runtime state, datasets and weights.
