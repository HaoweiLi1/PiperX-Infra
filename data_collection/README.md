# Recording and export

[Hardware](../docs/Hardware.md) · [Station page](../webpage/README.md) · [Training](../bench/README.md)

The recorder combines ordered RGB-D observations with every published servo tick.
It appends one episode per Start/Save pair to a local LeRobot v3.0 dataset.
Export selects complete episodes and preserves the declared meaning of the action.

## Record an episode

1. Start [station services](../docs/Hardware.md#3-start-the-station) and a control program.
   The recorder reads camera caches and servo history. It opens no devices.
2. In **Live**, enter a dataset name such as `Session01` and a separate **Episode task**.
   A blank name selects `real` or `simulated` according to the arm. Reusing a name appends an episode.
3. Choose **Record episode**, then **Save episode**. Keep the control program and cameras
   running until the state returns to `idle`. Check that `episodes` increased and `error` is empty.
4. Select the dataset and episode in **Replay**. Episode and frame indices start at zero.

The CLI supports the same recording fields. This example uses a Quest input and the mock arm.
The cameras and recorder still need to be running.

```bash
python -m scripts.data_collection.collect --input quest --arm mock --dataset Session01 --task "Move the arm."
```

The Quest left grip and the leader session's Enter key toggle recording using the service's current state.
The page's dataset name applies to starts from the page. Real-arm collection with `--arm real`
and `--input leader` or `--input quest` enables and moves the arm. Read the
[control limits](../README.md#control-limits) first.

### Recorder API

The [service](../scripts/data_collection/recorder.py) listens on loopback, port 5007 by default.
Applications use [client.py](client.py). The station page exposes its own [HTTP routes](../webpage/README.md).

| Request | Body | Result |
| --- | --- | --- |
| `GET /status` | — | State, frame and episode counts, path, error and capture quality |
| `POST /start` | `{"label":"Reach","dataset":"Session01"}` | Open an episode with fresh images and feedback |
| `POST /stop` | `{}` | Request the end of capture and enter `finalizing` |

### Capture and persistence

Each episode starts with the latest complete RGB-D pair from each camera. At matching
nominal rates, the next read is scheduled one period after the latest colour timestamp
in the previous set. Each view advances to its first fresh successor in the four-slot cache.
If a view has yet to advance, the recorder samples again on the servo cadence and keeps
the telemetry interval open. A different configured camera rate selects the latest frame.

Each row contains one frame per view. Independent cameras can expose at different times.
If one consistently produces more frames, some can expire or be overwritten before pairing.
Within each camera stream, `sequence` counts publications to the shared cache.
`color_frame_index` and `depth_frame_index` come from the two SDK frames. Reusing the latest
depth for a new colour frame retains the original depth index. Older files may lack SDK indices.

The next servo read identifies all ticks between frames. A FIFO transfers each frame and
its intervening ticks to one writer. The writer appends telemetry and lossless depth to
Arrow and sends RGB to a streaming AV1 encoder per view. Live recording creates no PNG sequence.

A slow write leaves frames queued in memory. Memory use grows if storage or encoding stays
slower than capture. At Stop, the sampler waits for the first command timestamp after the
request and includes all commands through the request. The writer drains the queue, finishes
the videos and closes the dataset before reporting success. A new episode can start after this.

An unavailable view, stale feedback, a missing servo tick, a change of control stream or a
writer error invalidates the current episode. A failed final save ends the recording service.
See `journalctl --user -u piperx-infra-recorder`. An interrupted save may leave uncommitted
files. Opening a dataset checks the episode counts and detects leftover staged PNGs.
Export also checks for uncommitted Parquet files. Neither path repairs recordings automatically.

## Verify a recording

Run the [read-only checker](verify.py) on a closed station dataset, including a recording
made with the mock arm. Offline simulations without sensor history use a different set of files.

```bash
python -m scripts.data_collection.verify datasets/original/Session01
```

The check reads the stored layout and timestamps, decodes every video and depth map, and
matches each Parquet state and action to its servo tick. It checks episode spans, task labels,
sensor and depth alignment, tick continuity and leftover files. A mismatch stops the check
with a nonzero exit status. Decoding can take significant CPU and disk bandwidth. The recorder
never runs this check during capture or save.

The JSON report includes tick counts and `unavailable` counts for velocity, torque and
grip force. A missing reading stays null. The recorder also exposes the following
metrics in its `quality` response.

| Field | Meaning |
| --- | --- |
| `fps` | Intervals divided by elapsed sample time, in Hz |
| `peak_spread_ms` | Largest span between the earliest and latest RGB timestamps in one row |
| `peak_depth_ms` | Peak offset per view, using device time for device pairing and host time for host pairing |
| `streams` | Skipped, repeated and missing indices, plus resets by view and source |
| `pending` | Live frames awaiting writer completion, excluding the open servo interval and encoder queues |
| `write_mb_s` | Average Linux process write accounting since Start, in MB/s, including buffered writes |

Read skips and repeats as observations. A gap can arise before publication or when the
recorder selects a later frame. A repeated depth index can be normal with host pairing.
These counts do not abort a recording. Decodability and internal consistency cannot prove
pixel identity without a reference image.

## Dataset layout

```text
datasets/original/Session01/
├── meta/                    # schema, tasks, statistics and episode offsets
├── data/                    # state, action, timestamps and indices in Parquet
├── videos/                  # one AV1 stream per observation.images.<view>
├── sensors/episode-000000.arrow
└── depth/episode-000000.arrow
```

| Field | Representation |
| --- | --- |
| `observation.images.fixed`, `observation.images.alternate` | RGB, 640 × 400 pixels, downsampled from 1280 × 800 |
| `observation.images.wrist` | RGB, 640 × 480 pixels, rotated upright |
| `observation.state` | Seven float32 values, measured joint angles 1–6 (rad) and total jaw opening (m) |
| `action` | Same order and units, command sent by the servo at the sampled tick |
| `task` | Episode instruction, stored by task index |
| `timestamp` | Episode frame index divided by the dataset rate, in seconds |

The [recording settings](../config/recording.yaml) define view names, rates and maximum sample ages.
Use the sensor file for acquisition times. Video timestamps follow the dataset rate.
The [schema](../src/utils/dataset.py) also defines the model observation.

## Sensor history

Each Arrow batch corresponds to an episode-local frame. The `sample` column holds its arm and
camera readings. The `intervening` column holds the remaining servo ticks up to the next frame
or Stop. The Arrow header stores the station profile at Start. Offline simulations and older
datasets may omit these files.

```python
from src.utils.dataset import iter_servo, read_sensors
from src.utils.paths import ORIGINAL_DIR

root = ORIGINAL_DIR / "Session01"
sample = read_sensors(root, episode=0, frame=0)
print(sample["arm"]["joint_efforts_nm"])
print(sample["cameras"]["fixed"]["recorded_intrinsics"])

for tick in iter_servo(root, episode=0):
    print(tick["sequence"], tick["command"]["monotonic_s"], tick["joint_velocities_rad_s"])
```

- Join images to servo history by `arm.sequence`. The iterator emits each tick once, including
  repeated image observations of the same tick. The configured servo rate is 200 Hz.
- The arm record contains angles, speeds (rad/s), efforts (N·m), jaw opening and force (N),
  enable state, tracking error, faults and command details. Missing readings remain null.
  The command distinguishes the policy target from the value sent by the servo.
- Each camera record identifies the device, serial, stream and sequence. It keeps device and
  host timestamps, colour controls, distortion and intrinsics for native, upright and recorded
  views. Remove identifying information before sharing original episodes.
- `T_reference_camera` maps physical camera coordinates to `base_link` for fixed views or
  `link6` for the wrist. `T_reference_upright` accounts for rotation. Translations use metres.
  Extrinsics remain null until calibration. The snapshot retains the encoder mapping and TCP offset.

## Depth

All three views record aligned uint16 depth at native resolution. Gemini pairs frames by device time.
DaBai uses the latest available depth when RGB arrives. Both timestamps are retained.
The depth map is already registered to the upright, full-resolution colour image.
`registered_depth` describes the SDK geometry before rotation, including translation in mm.

The writer stores horizontal differences modulo 65,536, adds 128, separates low and high bytes
and compresses with Zstandard level 1. Reading reverses each step. Zero is invalid.
Use `scale_mm` from the same frame when converting codes to distances.

```python
from src.utils.dataset import depth_views, read_depth
from src.utils.paths import ORIGINAL_DIR

root = ORIGINAL_DIR / "Session01"
print(depth_views(root, episode=0))
raw, meta = read_depth(root, episode=0, frame=0, view="fixed")["fixed"]
depth_m = raw.astype("float32") * (meta["scale_mm"] / 1000)
```

For RGB-only capture set `depth_views: []` and restart the cameras and recorder between sessions.
The sensor history remains available. Model observations and exports use RGB.

## Simulation

[write_simulation](recorder.py) writes a new `datasets/original/simulated/` in logical time.
Supply an iterable of episodes, each yielding one observation and absolute action per step.
A non-finite state or action, or a change of instruction within an episode, invalidates that episode.
Earlier completed episodes remain on disk.

```python
import numpy as np
from data_collection.recorder import write_simulation
from src.utils.dataset import observation

def frames(steps, task):
    for images, joints_rad, opening_m, command in steps:
        obs = observation(images, joints_rad, opening_m)
        yield dict(obs, task=task, action=np.asarray(command, np.float32))

# The simulator supplies steps with uint8 HWC images keyed by fixed, alternate and wrist.
write_simulation([frames(steps, "Reach")], fps=20)
```

## Export

Choose the action source according to what the original recorder stored. Both formats use
absolute joint angles and jaw width. The declaration controls [policy timing](../bench/README.md#policy-protocol).

| Action source | Meaning |
| --- | --- |
| `servo_command` | Command already sent at observation time. Use this for station recordings. |
| `policy_target` | Request from a policy, such as a simulation target before the next step. |

```bash
python -m scripts.data_collection.export datasets/original/Session01 datasets/refined/example --action-source servo_command
python -m scripts.data_collection.export "$SIM_DATASET" datasets/refined/targets --action-source policy_target
```

The [exporter](export.py) reads the source rate from metadata and samples at an integer stride
starting at frame zero. The default output rate is 10 Hz. Use `--episodes` to select episodes and
`--test-episodes` for the test split. At least one selected episode must remain in training.

A new output directory contains `train/`, optionally `test/`, and `manifest.json`.
The manifest records the source, rates, stride, robot type, action source and mapping from each
exported episode back to its original. State and action values pass through unchanged.
Use the mapping to locate depth and full-rate telemetry in the original recording.
