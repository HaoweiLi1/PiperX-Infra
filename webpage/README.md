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

**Live.** Choose a dataset name and enter the episode task. Click **Record episode** and
**Save episode**, or use Alt+R in Chrome on Linux. The recorder reports the current state,
including starts and stops from the physical controls. The page accepts two forms of
`POST /recording`. Unknown actions return HTTP 400 without changing the episode.

```json
{"action":"start","label":"Reach","dataset":"Session01"}
```

```json
{"action":"stop"}
```

**Diagnostics.** Drag or use the arrow keys to orbit. Scroll or use the zoom buttons to change
distance. **Overlay sent pose** adds the commanded pose in orange over measured feedback.
TCP coordinates use the base frame and millimetres. Servo frequency comes from changes in
sequence and command time on the same stream. Missing readings appear as a dash.

**Calibration.** Follow the [board and probe instructions](../docs/Hardware.md#4-calibrate-and-verify).
Touch calibration freezes the first view and highlights each corner. Change the wrist angle
for the check points. Hand-eye verification uses a fresh pose. **Check board position** tests
relative board motion only. Verification leaves the applied calibration unchanged.

**Replay.** Select an episode, pause and step through frames. Playback uses the episode video
offset and dataset rate. The browser needs AV1 decoding and requests video ranges directly.
**Inspect depth** reads one indexed depth map. Invalid pixels are black and distances use mm.
Use the [depth reader](../data_collection/README.md#depth) for numerical analysis.
**Inspect in MuJoCo** uses recorded joints, jaw opening and calibration with the current robot
and table meshes. **Camera parameters** shows optics and extrinsics where available.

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
