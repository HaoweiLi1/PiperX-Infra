# Measurements

## Concurrent recording and inference

Two 600 s runs on 2026-12-31 used three 30 Hz RGB-D publishers, a 200 Hz MockArm, Chrome
Live preview at 4 Hz per view and a warmed LaWAM checkpoint on the same host. The client
scheduled four of eight 10 Hz waypoints per request, giving each prediction a 400 ms window.

| Measure | PNG staging | Streaming AV1 |
| --- | ---: | ---: |
| Episodes saved / started | 1 / 3 | 1 / 1 |
| Frames saved / sampled | 9,011 / 17,950 | 18,001 / 18,001 |
| Stop to idle | ~61 s | 3.41 s |
| Temporary RGB images | 9.3 GiB | None |
| Servo interval p99 | 5.13 ms | 5.13 ms |
| Sampling interval p99 | 33.60 ms | 33.64 ms |
| Depth transform and write p99 | 6.34 ms | 8.05 ms |
| Prediction latency p99 | 159.09 ms | 160.12 ms |
| JPEG request p95 | 3.64 ms | 4.04 ms |

### Why the first run lost two episodes

The sampler waited for the preceding depth write and wrote telemetry itself. Falling more
than one frame period behind invalidated the open episode. At 175 s a depth write took
105 ms. The sampler missed its deadline by 44 ms and discarded 5,252 frames. At 299 s the
preceding write took 4 ms, but 79 ms elapsed between a read and the next depth write.
I/O pressure rose by 72 ms. A 49 ms deadline miss discarded another 3,687 frames.
The traces cannot isolate the cause of the second pause. The test driver restarted recording
after each failure. Only the last 300 s reached Stop.

A separate replay paused the depth writer for 105 ms or the telemetry writer for 79 ms
on frame eight. The previous recorder discarded both episodes. The streaming recorder saved
both, including all sampled RGB, depth and telemetry. These pauses reproduce the failure
mechanism independently of the SSD.

### Readback

The streaming run saved one 26.93 GiB episode. Depth occupied 26.80 GiB, 33.94% of the
original uint16 size. The first measurement preceded the Start reply by 5 ms. Including
both endpoints gave 18,001 samples over 600 s.

- Each AV1 stream decoded to 18,001 frames with matching dimensions and timestamps.
  All 54,003 depth maps matched the synthetic input pixel for pixel. Parquet state and
  action matched the sensor records. Replay and LeRobot opened the first, middle and last frames.
- This run sampled the latest camera slot. In the first four samples the fixed view skipped
  one source frame and repeated one. The wrist view skipped one. All other sequences were
  consecutive. No sampled rows were lost during persistence.
- All 120,000 saved servo ticks matched the independent reader through Stop on sequence,
  timestamps, tracking error and joint 1 feedback and command. The servo averaged 199.996 Hz.
  All 1,489 predictions arrived within 400 ms. All 7,200 preview requests returned HTTP 200.
- Recorder RSS rose from 1,424 to 1,605 MiB and measured 1,572 MiB after saving.
  The group reached 24 GiB including 18.7 GiB of file cache. No OOM kills occurred.
  This single episode cannot establish memory use across repeated recordings.

### Test setup

The host used 6 performance and 12 efficiency cores of a Core Ultra 9 285K, a 24 GiB cgroup
without swap, 44 RTX 5090 SMs under CUDA MPS, a 12 GiB device allocation budget and a Lexar
NM790 NVMe drive with ext4. This approximates 75% of the resources of a 275HX laptop with
32 GiB RAM and an RTX 5080 Laptop GPU. Power, thermals, USB and CAN were outside the test.

Publishers cycled through 24 MuJoCo poses with RGB noise and synthetic depth ramps, noise,
invalid pixels and frame identifiers. The poses were independent of the arm. Mock efforts
were zero. The second run placed high-rate diagnostic logs on tmpfs and polled for completion
every 50 ms instead of every second. Both runs wrote recordings to the same SSD.

### Sequential camera reads · 2026-12-31

With the same allocation and concurrent load, one recorder appended twelve six-second
episodes to one dataset. All three 30 Hz publishers ran continuously between episodes.
The first and last frames of each episode opened in Replay and LeRobot.

| Measurement | Result |
| --- | ---: |
| Samples saved | 12 × 181 |
| Repeated or missing sequences within episodes | 0 across all views |
| RGB frames decoded / depth maps matched pixel for pixel | 6,516 / 6,516 |
| Servo ticks matched through Stop | 14,429 |
| Predictions within 400 ms / preview requests with HTTP 200 | 190 / 918 |
| Sample interval, median / p99 | 33.33 / 38.92 ms |
| Timestamp spread across views, median / max | 11.27 / 25.88 ms |
| Stop to writer completion, median / max | 150 / 167 ms |

The sampler waited for a new frame 471 times. Between samples, 2,160 writer queue checks
and 2,148 checks of all three active encoders found no pending frames. These snapshots
exclude work in progress. Recorder RSS rose from 1,223 to 1,902 MiB with 25 open descriptors.

A separate recorder-only test wrote 40 short episodes. RSS reached 2,117 MiB at the end.
Requesting unused pages back from the allocator released 725 MiB, leaving 1,391 MiB
compared with 1,392 MiB after episode one. This diagnostic ran only after capture.
Neither test establishes long-term memory use.

Three synthetic clocks at 30.95, 31 and 31.05 Hz produced 137 consecutive sets in 4.4 s.
At 31, 30 and 30.1 Hz the faster view skipped two expired frames in 133 sets. One frame
per view per row cannot preserve unequal frame counts indefinitely.

### Recording quality and readback · 2026-12-31

The same twelve-episode test used independent synthetic offsets for RGB and depth indices.
All 2,172 rows and 14,428 servo ticks matched the independent trace. All 6,516 RGB frames
decoded, and all 6,516 depth maps matched the input pixel for pixel. Live and offline
reports agreed on frame rates, offsets and all nine counters. No skips, repeats or resets
were observed. Queue samples found no waiting frames. The three cameras ran with different
phases from the previous test.

| Measurement | Previous run | With quality reporting |
| --- | ---: | ---: |
| Servo interval p99 | 5.16 ms | 5.14 ms |
| Sample interval p99 | 38.92 ms | 35.19 ms |
| Depth write p99 | 6.15 ms | 5.72 ms |
| Prediction latency p99 | 159.63 ms | 159.84 ms |
| JPEG request p95 | 3.69 ms | 4.56 ms |
| Stop to writer completion, median | 150 ms | 151 ms |

All 190 predictions arrived within 400 ms. All 918 previews returned HTTP 200.
The longest sample interval was 46.62 ms. No camera publication was lost across that
interval. The largest timestamp spread between cameras was 28.17 ms.
Recorder RSS rose from 1,222 to 2,024 MiB. The cgroup peaked at 8.24 GiB.

In a separate recorder-only comparison, the test harness requested allocator releases
between short episodes. At episodes 20, 40, 60 and 80 the recorder retained 1,405,
1,422, 1,452 and 1,438 MiB RSS. The previous build retained 1,382, 1,394, 1,410 and
1,493 MiB. Both held 21 file descriptors. These runs cannot rule out slower growth.

## Streaming commands and driver faults · 2026-12-31

With the same one-second J1 ramp from 0 to 0.4 rad, the 200 Hz servo sent identical commands
for teleoperation and predictions sampled at 5, 10, 20, 30, 50 and 100 Hz. A first-order MockArm
with 52 ms lag measured 0.372781 rad after one second. This lag is a test input. Model timestamps
drive interpolation and expiration. Across 6,000 ticks each at 20, 52 and 100 ms simulated lag,
changing random targets every 50 ticks gave peak commanded speed 170°/s, acceleration 720°/s² and
jaw speed 0.2 m/s.

A fixed, freshly timestamped joint with no driver fault received the full 0.4 rad step.
The 30° tracking tolerance exceeds that step. A blocked 1 rad move tripped the tracking fault.
For a separate high-speed test, a fast simulated joint (0.1 ms lag) reached 170°/s before
its reading froze at 0.473054 rad. Injecting a driver stall on tick 56 used to leave a command
at 0.815941 rad after braking. Both model and teleoperation now command 0.473054 rad on that tick,
hold the grip and latch the fault. This is a discontinuous reset of the host position reference.
These tests do not measure impact force, firmware detection latency or physical stopping distance.

## Servo history and capture · 2026-12-31

On tmpfs, alternating three runs of 500 calls each with synthetic rows and a 200-sample window
gave these median times. A paused reader resumed after 2,000 writes and read sequences 2000–2199.
Three readers also checked 30,000 publications across stream restarts, wrap and slot growth.

| Operation | JSON snapshot (µs) | Shared ring (µs) |
| --- | ---: | ---: |
| Publish one tick | 52.88 | 9.46 |
| Read latest | 734.63 | 18.24 |
| Read seven new ticks | 741.65 | 43.91 |

Stop can fall between timestamping and publishing a command. An immediate read missed sequence 1007
in one run. Reading through the first post-stop timestamp and excluding it preserved the full interval.
The following five-second runs used a 200 Hz MockArm and 30 Hz image sampling. An independent poller
compared each command sequence and timestamp from just after Start through Stop. The saved interval also
includes the ticks at the first sample. Preview requested three RGB views at 4 Hz each and state at 2 Hz.

| CPU allocation and input | Frames | Ticks saved | Matched ticks | Tick p95 (ms) | Depth write p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Host, RGB-D | 151 | 1001 | 999/999 | 5.031 | 4.24 / 5.06 |
| Host, RGB-D with preview | 151 | 1005 | 1003/1003 | 5.031 | 5.10 / 5.97 |
| Host, RGB with preview | 151 | 1003 | 1001/1001 | 5.026 | — |
| Four CPUs, RGB-D | 150 | 992 | 990/990 | 6.362 | 4.30 / 5.04 |
| Four CPUs, RGB-D with preview | 151 | 996 | 995/995 | 6.610 | 4.37 / 5.29 |
| Four CPUs, RGB with preview | 151 | 999 | 998/998 | 5.075 | — |
| One CPU for servo, three for RGB-D and preview | 151 | 1008 | 1005/1005 | 5.135 | 4.98 / 10.03 |

All depth maps matched bit for bit. The four-CPU test used Linux affinity on CPUs 20–23
for synthetic camera publishers, capture, preview and servo. With preview, the RGB-D sampling
interval p95 was 33.44 ms sharing all four and 35.06 ms reserving one for the servo.
Host load and scheduling vary. Affinity was set only for this experiment. The recorder saves
every published tick, including timing jitter. It cannot restore cycles the servo never ran.

## Lossless depth · 2026-12-31

The same three synthetic uint16 images (two 1280 × 800, one 640 × 480) used a horizontal
ramp plus uniform noise from 0 through 24 codes. The table measures encoding and transforms
on one CPU, excluding file writes. Delta uses adjacent pixels within a row and a reversible
128-code offset. Each view can be decoded independently at any frame.

| Encoding | Fraction of raw bytes | Median CPU time per three views (ms) |
| --- | ---: | ---: |
| Byte planes + Zstandard 1 | 51.5% | 3.04 |
| Delta planes + Zstandard 1 | 34.0% | 3.97 |
| Delta planes + Zstandard 3 | 33.9% | 4.09 |
| Delta planes + LZ4 frame | 50.2% | 3.07 |
| PNG 1 | 46.6% | 64.62 |

Recorded depth including Arrow overhead was 242 MB for 151 frames, about 48 MB/s at 30 Hz.
Delta and Zstandard 1 took 18.1% of raw on a smoother ramp, 29.5% on a scene with holes and
depth edges and about 100% on uniformly random uint16 codes. Real scene content determines
the savings. A separate test round-tripped all 65,536 codes and the previous byte-plane layout.

## Station preview · 2026-12-31

The station process used 125,064 KiB before the first mesh request and 128,744 KiB afterwards.
Export ran in a temporary process. The first request took 0.517 s and a cached request took
0.215 ms with the Flask test client. The prior EGL path kept about 582 MiB resident.
Headless Chrome with software WebGL 2 fetched one 2,932,742-byte compressed scene across live
diagnostics and replay. Comparing 25 poses and two TCP offsets against MuJoCo gave
maximum pivot, slide and TCP position error of 2.32e-8 m. The browser test covered orbit, zoom, reset, sent-pose overlay,
recorded calibration and playback. It excludes network transport and a physical display.

## Model client timing · 2026-12-31

Two RTX 5090s served one short-run checkpoint each. For each process start, the client sent six
requests with three MuJoCo views and mock arm feedback. Times cover the WebSocket call including
model execution, excluding rendering and checkpoint loading.

| Model | First call without warm-up | First call after warm-up | Next five after warm-up | Shape |
| --- | --- | --- | --- | --- |
| π0.5 | 495 ms | 123 ms | 122–130 ms | 10 × 7 |
| LaWAM | 723 ms | 93 ms | 92–116 ms | 8 × 7 |

The four scheduled steps at 10 Hz cover 400 ms. The cold clients skipped both first responses.
With one warm-up before opening the socket, both first responses arrived within the window.
With interpolation from the observation command, two more runs gave 119 and 127 ms for π0.5,
95 and 96 ms for LaWAM. In the last run, service startup including model loading and warm-up took
163 s and 12 s respectively. These small samples do not measure sustained throughput or task performance.

## Tracking a model command · 2026-11-21

The earlier streaming controller rejected π0.5 commands after 3–6 s. At 27°/s the arm lagged beyond
the executor's 0.12 s allowance. The station bounded the joint goal to 0.06 rad from feedback and
the jaw goal to 10 mm from feedback. A paired hardware check recorded 0.52° on J1 and 1.4 mm of jaw
travel across 21 requests, each taking at most 26 ms.

Those offsets and request times describe the earlier executor. The current station uses its shared
servo for paired joint and jaw commands, with the same limits as the other control sources.

## Station measurements · 2026-11-20 to 2026-12-03

These hardware measurements used the firmware and settings in service on the dates shown.
The original per-tick hardware traces are unavailable here. Current values are in
[robot.yaml](../config/robot.yaml). The December limits, new recorder and present teleoperation
path have separate software tests.

### Control mode and rate

On 2026-11-20 the station compared identical trajectories at 40°/s and 115°/s².
The test moved J1–J3 by 15° each, J5 by 8°, and J2 and J3 together by 12°.
Values are averages across the moving joints.

| Mode and rate | Lag | Peak tracking error | Final error |
| --- | --- | --- | --- |
| MOVE J, 50 / 100 / 200 Hz | 65 / 57 / 52 ms | 2.44 / 2.23 / 2.11° | 0.017 / 0.019 / 0.013° |
| Fast response, 50 / 200 Hz | 94 / 83 ms | 3.35 / 3.07° | 0.34 / 0.32° |
| Earlier ROS 2 MOVE J, 200 Hz | 60 ms | 2.31° | 0.018° |

MOVE J at 200 Hz gave the smallest lag. In fast response mode, a ten-second hold at
50 Hz had a 20.0 ms median and 21.6 ms maximum interval, with median feedback age 5.1 ms.
Eight-degree steps at 15°/s produced 91–135 ms lag and 1.4–2.2° peak error.
J6 did not respond to a 0.4° command. Older Quest recordings at 30 Hz showed 96–142 ms lag.
Normal exit and an aborted hold left motors enabled with no observed drift over ten seconds.

On 2026-11-21, firmware S-V1.9-1 on H-V1.2-1 reported 3.0 rad/s and 5.0 rad/s² joint limits.
All six firmware collision protection levels read zero. The old 5° tracking tolerance was almost
reached on an extended-arm return to READY, with 4.67° peak error on J4. The move took 1.24 s
and finished within 0.2°. In a 45°/s move, a firmware speed setting of 25% held J4 to
42.3–42.9°/s with error up to 5.0°. At 50% and 100% it reached 44°/s with 4.3–4.4° error.
At 40°/s, joint accelerations of 120, 160 and 180°/s² gave peak errors of 1.7–2.7°,
1.7–2.8° and 1.8–2.9° respectively, with lag of 54–66 ms and final errors below 0.04°.

Two separate reconnects after a different driver or mode showed initial changes of about
0.4° and 0.45°. Their cause was not established.

### Control process and stopping

Planning and control in one Python process produced a 109 ms hardware cycle during planning.
In mock tests, 16% of intervals exceeded 10 ms while solving IK, planning and checking collisions.
Shortening the Python thread switch interval to 0.5 ms reduced this to 2%. Moving control to
its own process reduced it to 0.2–0.4%, comparable to idle. The scheduler was not real-time.

| Hardware check | 2026-11-20 | 2026-11-21 |
| --- | ---: | ---: |
| Maximum idle cycle | 9.5 ms | 6.0 ms |
| Maximum hold cycle during repeated planning | 11.0 ms | 8.2 ms |
| Time from Stop to stationary command on a line | 285 ms | 295 ms |
| Command deviation from path | 0.008 mm | 0.008 mm |
| Measured deviation from path | 0.90 mm | 0.57 mm |

Both stops came 0.35 s into a line. On November 21 the peak deceleration was 152°/s².
Stopping the opening gripper held the commanded width. Killing the application during a line
caused the control process to brake along the plan and exit. These values do not predict
braking distance under the current acceleration settings.

### Leader tracking and shared limits

Thirteen recordings on 2026-12-03 covered 5.3 minutes with a 180°/s, 720°/s² controller.
The hand peaked at 244°/s and exceeded 172°/s for 0.05% of motion time. The follower peaked at
115°/s. Simultaneous joint error was within 11.4° for 99% of samples and reached 21°.
Median lag from command to feedback was 82 ms. A 2 N jaw command gave 2.3 N measured force.
The present 5 N setting has no corresponding force measurement.

Offline playback through the 170°/s, 720°/s² ramp put command error within 4.7° for 99%
of samples, compared with 27.9° at 45°/s and 180°/s². In a separate 12-episode comparison,
unsmoothed velocity feed-forward reduced that error to 1.5° and peak error from 13.3° to 6.1°,
with overshoot on abrupt stops. The default uses smoothing without velocity feed-forward.

### Encoder and table geometry

The 2026-11-17 Reset pose used a visually level gripper. All vectors below are in degrees.

| Quantity | J1 | J2 | J3 | J4 | J5 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Taught encoder pose | 0.018 | 35.724 | −66.854 | 47.638 | 1.563 | 0.404 |
| Earlier Reset | 0.081 | 35.820 | −66.897 | 37.390 | −1.838 | 0.473 |
| Configured model offsets | 0.063 | 0.096 | −0.043 | −12.293 | −3.401 | 0.069 |

The offsets combine the previous J4 offset of −2.0446° with the difference between the two
Reset poses. On November 30 the model placed fingertips about 3 cm below their physical position,
triggering table contacts during grasping. The table tolerance changed from 5 to 50 mm.

Offline wrist depth from 11 stationary poses on December 3 gave these estimates.

| J4 offset | Table tilt | Height difference |
| --- | ---: | ---: |
| −12.3° | 9.7° | 92 mm |
| −2.0° | 0.9° | 9 mm |

Fitting the depth data directly gave −2.7°. Joint fits of probe length and J4 on seven touch
points each gave −2.1 ± 0.2° on October 18 and −4.0 ± 0.5° on November 16.
RMS error was 2–3 mm, compared with 14–21 mm using −12.3°. The fitted 180 mm probe length
measures the probe tip, not the fingers. With −2.0° the modeled fingertips reached 14 mm
below the table. The fixed camera showed 12.8° of table tilt versus 0.8° at calibration.
These estimates did not change joint zeros, taught poses or table geometry.

On December 3 the 5 mm self-contact tolerance produced no self-contact over 10,638 recorded
poses. It detected 78 of 4,000 random poses, compared with two at 50 mm. The base was absent
from that historical check. The current model includes it.

### Camera calibration

A December 3 simulation used an 88 × 66 mm board, 0.2-pixel corner noise and 0.03° encoder noise.
With correct joint origins, median fixed-camera position error was 0.7 mm and the maximum
about 3 mm. A separate historical fit with 9.6° of injected J4 error recovered J4 within
about 0.1° for 150 fixed-camera trials. Three of 150 wrist trials requested new images.
The rest recovered J4 within 0.4°, with possible errors of several degrees on J2.
Current calibration keeps joint offsets fixed.

Simulated detection exceeded 90% within 0.55 m. Historical USB 2 capture on the second
Gemini 335L delivered about 11 fps at 640 × 480 before disconnection. Use USB 3 for that view.
