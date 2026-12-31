<div align="center">

# PiperX-Infra

<strong>PiPER-X control, full-rate telemetry and RGB-D recording for robot learning</strong>

<h3>
<a href="#quick-start">Quick start</a> ·
<a href="docs/Hardware.md">Hardware</a> ·
<a href="webpage/README.md">Station page</a> ·
<a href="docs/MEASUREMENTS.md">Measurements</a>
</h3>

</div>

---

## Overview

**PiperX-Infra** runs one PiPER-X station. A leader arm, Quest 3 controller or learned policy
produces timed waypoints. One servo sends the commands and publishes measured feedback.
A recorder pairs those signals with three RGB-D views. The same interfaces support a simulated
arm with feedback lag and MuJoCo rendering. Applications supply the task and success criteria.

```mermaid
flowchart LR
    Human["Leader or Quest"] -->|Action| Servo["200 Hz servo"]
    Model["Model policy"] -->|Action| Servo
    Servo <-->|Commands and feedback| Arm["PiPER-X or MockArm"]
    Servo -->|Every tick| Ring["Servo history"]
    Ring --> Rec["30 Hz recorder"]
    Ring -->|Measured state| Model
    Cameras["3 RGB-D cameras"] -->|Shared frames| Rec
    Cameras -->|RGB| Model
    Rec --> Dataset["LeRobot + Arrow"]
    Dataset -->|Export| Bench["Training and serving"]
    Bench -->|Predictions| Model
```

## Quick start

### 1. Install and test without hardware

Run from the repository root on Linux. See [installation](install/README.md) for dependencies,
data drive setup and pinned model downloads. The following checks need no physical devices or weights.

```bash
bash install/setup.sh --create-env             # once on a new machine
conda activate piperx-infra
python -m install.check_environment
MUJOCO_GL=egl python -m pytest tests/test_bench.py -k rendered_policy
python -m pytest tests/test_data_collection.py -k 'simulation_round_trip or camera_cache_feeds'
```

The first test runs a local policy against rendered feedback. The other two check episode export and
whether recording and inference see the same pixels and joint measurements.

### 2. Record and inspect an episode

Follow the [hardware guide](docs/Hardware.md) to map cameras, check CAN and start the station.
With a control program running, open **Live**, choose `Session01` as the dataset and enter the task.
Record and save an episode. Wait for the episode count to increase, then open **Replay**.
Inspect the RGB views, depth and arm pose at the same frame.

For an existing recording, the following reads the first frame and counts all servo ticks in episode zero.

```python
from pathlib import Path

from src.utils.dataset import iter_servo, read_sensors

root = Path("datasets/original/Session01")
sample = read_sensors(root, episode=0, frame=0)
print(sample["arm"]["sequence"], sample["cameras"]["fixed"]["intrinsics"])
print(sum(1 for _ in iter_servo(root, episode=0)))
```

### 3. Train and run on the mock arm

The example uses the dataset from step 2. Run from the root with the data drive mounted.
Replace `<run>` with the directory printed by the trainer.
The default training recipe uses two GPUs. The short run below makes one optimizer update.
If you already have a checkpoint, skip to the serving command.
Use `--dry-run` to inspect a command without training. Replace `pi05` with `lawam` for LaWAM.

```bash
python -m install.weights
python -m scripts.data_collection.export datasets/original/Session01 datasets/refined/example --action-source servo_command
python -m scripts.bench.finetune pi05 datasets/refined/example/train --smoke --steps 4
python -m scripts.bench.serve "weights/finetuned/pi05/<run>/run/checkpoints/last/pretrained_model"
```

In a second terminal with the same environment, run until Ctrl-C.

```bash
MUJOCO_GL=egl python -m scripts.bench.run_policy --arm mock --images mujoco --task "Move the arm."
```

Use `--images cameras` to exercise station caches with the mock arm. Black frames only test the protocol.

## Pipeline

| Stage | Input | Output | Entry |
| --- | --- | --- | --- |
| Control | Leader, Quest or model | Timed joint and gripper commands, servo telemetry | [src](src/README.md) |
| Record | RGB-D, calibration, telemetry, command and task text | Append-only LeRobot v3.0 episodes | [collect](scripts/data_collection/collect.py) |
| Export | Whole recorded episodes and action source | Training split, optional test split and manifest | [export](scripts/data_collection/export.py) |
| Fine-tune | Training split, base weights and optional sample starts | π0.5 or LaWAM checkpoint with provenance | [finetune](scripts/bench/finetune.py) |
| Serve | Checkpoint and its policy contract | Loopback WebSocket server | [serve](scripts/bench/serve.py) |
| Run | Server, task text and fresh observations | Policy actions through the same control process | [run_policy](scripts/bench/run_policy.py) |

Only [src/robot](src/robot) sends commands. Policy inference can block while the servo continues
to interpolate, enforce limits, and hold when an action expires. The recorder and model use
[the same observation builder](src/camera/cameras.py). The bench consumes exported files
and serves predictions without importing the collection library.

The [station page](webpage/README.md) monitors camera caches and a one-second servo ring in shared memory.
It calibrates cameras, controls recording and replays saved episodes. WebGL 2 draws the measured and sent
poses in the browser from a single download of the MuJoCo meshes and joint geometry.
The page never writes to CAN. Live diagnostics use the current encoder mapping.
Replay uses the calibration saved with the episode.

### Data and timing

- RGB views are `fixed` and `alternate` at 640 × 400, and `wrist` at 640 × 480.
- Pick a dataset name and a separate episode task on the station page or use `--dataset` and `--task`.
  Leaving the name blank on the page uses `real` or `simulated` for the active arm.
- Station recordings include [sensor data](data_collection/README.md#传感器记录) and lossless registered
  uint16 depth for all three views by default. Indexed Arrow files retain velocities, efforts, camera
  identity, timestamps, optics and applied extrinsics. Uncalibrated views keep null extrinsics.
- `observation.state` holds six measured joint angles in radians and jaw opening in metres.
  `action` uses the same order and absolute units. `task` is the episode instruction.
- The recorder samples each camera's latest frame at 30 Hz. Independent camera clocks can
  produce repeated or skipped image sequences. The same episode keeps every 200 Hz servo tick in the sensor
  file. Join by sequence, or use `iter_servo(root, episode)` to read the original timeline.
  Export uses the source metadata and defaults to 10 Hz.
  Split by episode. The [dataset manifest](data_collection/README.md#录制格式) preserves the mapping.
- A `servo_command` was already sent at the observation time. Chunk serving skips that first label.
  A `policy_target` is a request and keeps label zero. Both models learn relative joint offsets and
  absolute jaw widths. Their saved processors recover absolute actions for the servo.

## Extension points

| Change | Interface |
| --- | --- |
| New input device or planner | Implement [Policy.act](src/robot/arm.py) and pass it to [follow](src/robot/control.py). |
| External chunk model | Provide [metadata and infer](src/policy/model.py) in process or speak `piperx-infra-policy` over WebSocket. |
| New training recipe | Adapt the [bench](bench/README.md) command, processors, weight installer and loader. |
| New driver | Implement [Arm](src/robot/arm.py) and register it in [station_arm](src/robot/motion.py). The model assumes six joints and one jaw. |
| Camera or view selection | Set `config/camera.yaml`, `config/recording.yaml` and view roles in `config/bench.yaml`. |

A local hold policy can repeat the measured pose. The [rendered example](tests/test_bench.py)
shows how to connect a model to the control process.

```python
import numpy as np
from src.policy.model import PROTOCOL
from src.utils.dataset import ACTION_CONTRACT

class HoldModel:
    metadata = dict(protocol=PROTOCOL, action_contract=ACTION_CONTRACT, inference="chunk", fps=10)

    def infer(self, observation):
        return np.tile(observation["observation.state"], (4, 1))
```

## Validation

The [ten-minute load test](docs/MEASUREMENTS.md#concurrent-recording-and-inference)
exposed two recording deadline misses with concurrent inference and live preview.
The recorder discards an open episode when it falls more than a frame period behind.

See [bench results](bench/README.md#已经验证的) for short training and inference checks,
[recording checks](data_collection/README.md#已经验证的) for synthetic capture, and
[measurements](docs/MEASUREMENTS.md) for historical hardware evidence.
The [station entry](bench/README.md#station-entry) starts from the measured pose and streams joint and jaw
commands together. The timing notes distinguish earlier hardware measurements from current synthetic checks.

## Control limits

The [servo](src/robot/servo.py) uses [robot.yaml](config/robot.yaml) and URDF joint limits.
Model predictions are checked for shape and finite values, then clipped to the arm ranges. The servo
rejects invalid actions. Model fps sets the waypoint timeline. Every streaming source uses the same
speed and acceleration ramp. With fresh, stationary feedback and no driver fault, a target inside
the 30° tracking tolerance can be sent in full, including a 0.4 rad step.
[Simulated tests](docs/MEASUREMENTS.md) cover both a silent block and a driver-reported stall.
The servo limits joint speed to 170°/s and
acceleration to 720°/s². The configured jaw force is 5 N. The CAN writer is exclusive.

- Expired actions, feedback older than 0.5 s and worsening model collisions trigger holds.
  A fresh valid target can resume tracking once the condition clears.
- Driver faults and tracking errors over 30° latch. A model session ends on a latched fault.
  On a joint stall or collision report with fresh feedback, the servo replaces the outstanding joint
  command with measured angles and keeps the grip. Clear the cause before restarting.
  See [teleoperation recovery](src/README.md).
- Self-contact tolerance is 5 mm. **Table tolerance is 50 mm**, which leaves weak table protection.
  [J4 zero uncertainty](src/README.md#没有验证过的) remains documented. No zero corrections are applied by the policy.
- The software has no person detection or torque cutoff. A software hold keeps the grip and power.
  Hardware emergency stopping is separate.

## Structure

The linked guides cover each component and its public interfaces.

| Path | Responsibility |
| --- | --- |
| [src/](src/README.md) | Robot, teleoperation, camera, policy and shared utilities |
| [data_collection/](data_collection/README.md) | Recorder, client, simulation writer and export |
| [bench/](bench/README.md) | Sampling, training, checkpoint loading and serving |
| [scripts/](scripts) | CLI entry points and station service management |
| [webpage/](webpage/README.md) | Station and Quest pages. The station page has no login. |
| [config/](config) | Hardware profiles, ports, limits, recording layout and training recipes |
| [install/](install/README.md), [external/](external/README.md) | Environment, pinned sources, patches and vendor assets |
| [tests/](tests), [docs/](docs) | Contract tests, regression tests and measurements |
| `datasets/`, `weights/` | Ignored links to the data drive under `~/hdd1/PiperX-Infra/` |
| `logs/` | Ignored diagnostics, calibration sessions and runtime state |

See [AGENTS.md](AGENTS.md) for repository conventions. Keep recordings, model weights,
camera serials and logs local.

## Acknowledgements

The station uses the AgileX PiPER-X model and arm SDK, Orbbec SDK, MuJoCo, LeRobot
and the OpenPI client. See [external sources](external/README.md) for upstream revisions,
vendor licenses and local patches.
