<div align="center">

# PiperX-Infra

**PiPER-X control, RGB-D recording and policy deployment for robot learning**

[Quick start](#quick-start) · [Pipeline](#pipeline) · [Hardware](docs/Hardware.md) · [Station](webpage/README.md) · [Measurements](docs/MEASUREMENTS.md)

[![PiPER-X in MuJoCo with a tool path, wrist RGB, side depth and two feedback traces](docs/assets/arm.webp)](docs/assets/arm.mp4)

*MuJoCo simulation · 200 Hz mock arm feedback · 30 fps video* &nbsp; · &nbsp; [Watch MP4 · 8 s](docs/assets/arm.mp4)

</div>

## Overview

**PiperX-Infra** runs one PiPER-X station. Drive the arm with a leader, a Quest controller
or a learned policy. Record three RGB-D views alongside measured joints and sent commands,
then export episodes for training. The same control interface runs on a physical PiPER-X or
a simulated arm.

The demo uses a scripted joint trajectory. The green trace follows the tool tip. The wrist
image, side depth map and plots come from the same simulated motion.

## Pipeline

[![Control, recording and learning at one PiPER-X station](docs/assets/pipeline.svg)](docs/assets/pipeline.svg)

**Control.** A [policy](src/robot/arm.py) supplies timed waypoints. The [servo](src/robot/servo.py)
runs independently at 200 Hz and owns the arm connection. It interpolates commands and
holds position when an action expires.

**Recording.** The [recorder](data_collection/README.md#capture-and-persistence) pairs each
set of images with arm feedback and keeps every servo tick between frames. The model
and recorder share an [observation builder](src/camera/cameras.py).

**Learning.** [Export](scripts/data_collection/export.py) splits the data by episode.
[Fine-tune](scripts/bench/finetune.py) π0.5 or LaWAM, [serve](scripts/bench/serve.py)
the checkpoint and [run the policy](scripts/bench/run_policy.py) through the same servo.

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
Open **Servo timeline** to follow a joint between images. Select a tick to inspect its pose
alongside the recorded RGB and depth.
For terminal operation, see the [collection command](scripts/data_collection/collect.py).

After the last save, [verify the recording](data_collection/README.md#verify-a-recording) before export.

```bash
python -m scripts.data_collection.verify datasets/original/Session01
```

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

## Station

The [station page](webpage/README.md) shows live views, diagnostics, calibration and replay.
The browser renders measured and sent poses from MuJoCo geometry using WebGL 2.
The page reads telemetry and sends no CAN commands.

[![Replay of a simulated episode showing the recorded arm pose, camera metadata and joint feedback](docs/assets/replay.png)](webpage/README.md#station)

*Simulated recording. The vertical cursor marks one servo tick. The traces compare the policy
target, sent command and measured joint angle. The sidebar identifies the paired camera frames.*

### Data and timing

- RGB views are `fixed` and `alternate` at 640 × 400, and `wrist` at 640 × 480.
- Pick a dataset name and a separate episode task on the station page or use `--dataset` and `--task`.
  Leaving the name blank on the page uses `real` or `simulated` for the active arm.
- Station recordings include [sensor data](data_collection/README.md#sensor-history) and lossless registered
  uint16 depth for all three views by default. Indexed Arrow files retain velocities, efforts, camera
  identity, timestamps, optics and applied extrinsics. Uncalibrated views keep null extrinsics.
- `observation.state` holds six measured joint angles in radians and jaw opening in metres.
  `action` uses the same order and absolute units. `task` is the episode instruction.
- The recorder follows each 30 Hz camera [in sequence](data_collection/README.md#capture-and-persistence).
  Preview and inference read the latest frame. The sensor file retains every 200 Hz servo tick.
  Use `iter_servo(root, episode)` to read the original timeline.
  Export uses the source metadata and defaults to 10 Hz.
  Split by episode. The [dataset manifest](data_collection/README.md#dataset-layout) preserves the mapping.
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

The [recording measurements](docs/MEASUREMENTS.md#concurrent-recording-and-inference) cover
three RGB-D streams, 200 Hz telemetry, browser preview and local inference on one host.
See [model checks](bench/README.md#validation) for short training and inference tests and
[station entry](bench/README.md#station-entry) for hardware operation.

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
  [J4 zero uncertainty](src/README.md#encoder-mapping) remains documented. No zero corrections are applied by the policy.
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

Keep recordings, model weights, camera serials and logs local.

## Acknowledgements

The station uses the AgileX PiPER-X model and arm SDK, Orbbec SDK, MuJoCo, LeRobot
and the OpenPI client. See [external sources](external/README.md) for upstream revisions,
vendor licenses and local patches.
