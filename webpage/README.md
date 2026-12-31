# Station and Quest pages

[Hardware setup](../docs/Hardware.md) · [Recording format](../data_collection/README.md#dataset-layout)

## Station

With the station idle, run `scripts/station.sh start page` and open [the station](http://127.0.0.1:5001/).
The page uses Flask, native browser video and WebGL 2. It reads camera caches, servo history and
local episodes. The station page can control recording and apply calibration. It sends no arm commands.

| Page | Main controls | Data source |
| --- | --- | --- |
| Live | Select a view, inspect depth, record and save | Shared camera caches and recorder |
| Diagnostics | Inspect measured, requested and sent poses, speed, torque, gripper, CAN and holds | Servo telemetry and kernel counters |
| Calibration | Capture, undo, solve, apply and verify | RGB, measured encoders and calibration sessions |
| Replay | Select dataset, episode and frame, inspect depth and pose | Episode metadata, AV1 video and Arrow |

The screenshots use MuJoCo camera views, simulated feedback and a synthetic ChArUco board.
The probe offset shown is an example. Measure the offset on your own tool before calibration.

### Live

![Three simultaneous camera previews with recording controls and measured joint positions](../docs/assets/live.png)

Use the expand button to see one camera at full resolution. The other previews pause until
you return to the grid. **Depth** switches only the selected view. Neither control changes the recording.

Choose a dataset name and enter the episode task. Click **Record episode** and
**Save episode**, or use Alt+R in Chrome on Linux. The recorder reports the current state,
including starts and stops from the physical controls. The page accepts two forms of
`POST /recording`. Unknown actions return HTTP 400 without changing the episode.

```json
{"action":"start","label":"Reach","dataset":"Session01"}
```

```json
{"action":"stop"}
```

**Recording quality.** Live shows the observed rate, largest RGB spread and depth offset,
pending frames and process writes. Expand **Frame counters** to compare each camera's
publication sequence with its SDK colour and depth indices.
See [metric definitions](../data_collection/README.md#verify-a-recording).

### Diagnostics

![Sent pose over measured joints, tool coordinates and servo telemetry](../docs/assets/diagnostics.png)

Drag or use the arrow keys to orbit. Scroll or use the zoom buttons to change
distance. **Overlay sent pose** adds the commanded pose in orange over measured feedback.
TCP coordinates use the base frame and millimetres. Servo frequency comes from changes in
sequence and command time on the same stream. Missing readings appear as a dash.

### Calibration

![Six detected corners with a ring around the next probe point](../docs/assets/calibration.png)

Follow the [board and probe instructions](../docs/Hardware.md#4-calibrate-and-verify).
For **Touch points**, the first image stays fixed. Touch the intersection inside the orange ring,
let the arm settle and select **Record point**. Change the wrist angle for the two check points.
Hand-eye verification uses a fresh pose. **Check board position** tests
relative board motion only. Verification leaves the applied calibration unchanged.

### Replay

![Recorded joint feedback and the servo timeline](../docs/assets/replay.png)

Select an episode, pause and step through frames. Playback uses the episode video
offset and dataset rate. The browser needs AV1 decoding and requests video ranges directly.
**Depth** reads one indexed depth map. Invalid pixels are black and distances use mm.
Use the [depth reader](../data_collection/README.md#depth) for numerical analysis.
**MuJoCo** uses recorded joints, jaw opening and calibration with the current robot
and table meshes. Select **RGB** and **Play** to resume video playback. **Camera parameters** shows optics
and extrinsics where available.

#### Servo timeline

Expand **Servo timeline** to compare target, sent and measured positions. Select a joint
for speed or torque, or **Jaw** for opening and force. Time runs from the first recorded
command. Thin vertical lines mark the tick sampled for each image. The blue curve is measured
feedback, the grey line is the command sent to the arm and the dashed line is the target.

Click the trace or use the lower slider's arrow keys to inspect a tick. Each image owns
its sampled tick and the following ticks up to the next image. The final image includes
the remaining ticks through Stop. A tick updates the joint table and MuJoCo pose while
the camera keeps the owning image. Switching views preserves the tick.

The browser requests one second of image indices at a time from
`GET /episodes/Session01/0/timeline/0/30` for a 30 Hz recording. The last index is exclusive.
The server reads only those sensor batches. With the panel closed, playback makes no
timeline requests. Older episodes without intervening ticks retain frame inspection.

## Rendering and traffic

The server compiles the MuJoCo scene in a temporary process on first use. It caches the compressed
mesh and joint geometry for Diagnostics and Replay. The browser computes forward kinematics and
redraws on pose or viewpoint changes. Restart the page service and reload after editing the scene.

`GET /scene` returns a gzip-compressed payload. The first line is JSON with joint axes, pivots,
TCP and link6 transforms, offsets and mesh ranges. Vertex data uses six little-endian float32
values per vertex for position (m) and normal, followed by uint32 triangle indices.

Live requests at most four JPEGs per second per camera. Overview images use the recording width.
Zoom uses the native resolution. The frame routes return binary JPEGs with metadata in `X-Frame`.
Status updates twice per second and recording state once per second. Hidden tabs suspend polling.
Diagnostics and Replay do not request live images. The page loads no model weights.

## Quest

The Quest input session starts the headset page. The local vendor assets support offline use.
When the servo holds, the status card and right controller show **ARM HOLDS** and the reason.
See [control limits](../README.md#control-limits) for recovery.

## Network access

Neither page requires a login. The station page binds to all interfaces. A client on the network
can view cameras and recordings, start and stop episodes and apply calibration. Use a trusted network.
The headset page binds to loopback for the mock arm and to the configured hotspot for a physical arm.
Devices on the hotspot can send controller input. Reserve it for the headset.
