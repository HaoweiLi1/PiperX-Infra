# Station hardware

[Installation](../install/README.md) · [Station page](../webpage/README.md) · [Control limits](../README.md#control-limits)

Run commands from the checkout root in the `piperx-infra` environment. For a software-only checkout,
use the [mock tests](../README.md#quick-start). This guide covers the Linux station with three Orbbec
cameras and one PiPER-X follower. A leader arm and a Quest 3 are alternative inputs.

## 1. Map the devices

| Role | Connection | Profile | Where to set it |
| --- | --- | --- | --- |
| PiPER-X with gripper | SocketCAN `can0` | 1 Mbit/s, MOVE J | [robot.yaml](../config/robot.yaml) → `can.arm` |
| Optional leader | SocketCAN `can1` | Feedback only | [robot.yaml](../config/robot.yaml) → `can.leader` |
| Fixed Gemini 335L | USB 3 | 1280 × 800, 30 Hz | [camera.yaml](../config/camera.yaml) → `fixed_gemini335l` |
| Second Gemini 335L | USB 3 | 1280 × 800, 30 Hz | `alternate_gemini335l` |
| Wrist DaBai | USB | 640 × 480, 30 Hz requested, rotated 180° | `dabai` |
| Optional Quest 3 | Dedicated hotspot | HTTPS on `10.42.0.1:8443` | [teleop.yaml](../config/teleop.yaml) → `headset` |

The rates above are stream settings. Check the actual rate for each device. The second Gemini
[previously ran on USB 2](MEASUREMENTS.md). Check the negotiated link with `lsusb -t`.
Identify the two fixed cameras by serial number before mounting them.

```bash
lsusb -t
lsusb -v -d 2bc5: 2>/dev/null | grep -E 'iProduct|iSerial'
cat /sys/module/usbcore/parameters/usbfs_memory_mb
df -h /dev/shm datasets
ip -details link show type can
```

Create the ignored `config/camera_serials.yaml` with the serials reported by the devices.
Use quotes to preserve leading zeros. Check the mapping in Live by moving a hand in front of one camera at a time.

```yaml
fixed_gemini335l: "FIXED_SERIAL"
alternate_gemini335l: "ALTERNATE_SERIAL"
dabai: "WRIST_SERIAL"
```

The previous three-camera RGB-D station used `usbcore.usbfs_memory_mb=256` at boot.
The [vendor USB rules](../external/OrbbecSDK/99-obsensor-libusb.rules) describe device permissions.
When a worker cannot open a camera, check permissions, its serial and any competing SDK viewer.
Each worker owns one camera. Preview, inference and recording read its shared cache.
After a cache format change, restart the camera workers and their readers together between sessions.

## 2. Check CAN and storage

Identify the adapter connected to the follower before configuring the link. The setup command takes
the interface down and brings it back up with sudo. Run it only while the station is idle.
Configure `can1` only for leader teleoperation.

```bash
bash install/setup.sh can can0 1000000
bash install/setup.sh can can1 1000000
python -m src.robot.can_link --exclusive
```

The Python check tests the configured follower interface and competing sockets. A successful exit
does not establish that the motors are enabled or that feedback is current. The control program
owns the arm separately from the station services. Review the [control limits](../README.md#control-limits)
before starting a program that moves the arm.

Verify the [data drive and symlinks](../install/README.md#data-and-weights) on this machine.
Live recording encodes RGB during capture and stores depth and telemetry alongside the videos.
At these resolutions, uncompressed uint16 depth alone is 141.3 MB/s across the three views.
Compression depends on scene detail and noise. A short trial on the target disk measures both
sustained write throughput and final size.

## 3. Start the station

The launcher uses systemd user units. It starts cameras, the recorder and the page. It sends no motion commands.
The station page listens on all interfaces without a login. Use a trusted network.
The recorder and model server use loopback. See [ports.yaml](../config/ports.yaml).

```bash
scripts/station.sh start
scripts/station.sh status
journalctl --user -u piperx-infra-camera-fixed_gemini335l -n 30
journalctl --user -u piperx-infra-recorder -n 30
```

Open [Live](http://127.0.0.1:5001/) and inspect RGB and depth for each camera.
Diagnostics needs a running control program for measured joints and commands.
When editing `depth_views` in [recording.yaml](../config/recording.yaml), restart cameras and the
recorder together between sessions.

## 4. Calibrate and verify

Print the [ChArUco board](../config/calibration/charuco_board_A4.pdf) at actual size.
Measure the 100 mm line and mount the board on a rigid backing. Calibration reads live joint feedback.
The operator positions the arm. The page only samples poses.

| Method | Setup | Independent check |
| --- | --- | --- |
| Hand-eye | Attach the board to the gripper for a fixed camera, or fix it to the table for the wrist camera. Vary orientation about two axes. | Fit 12 poses, reserve 4 for validation. Use **Verify applied calibration** at a fresh pose. |
| Touch | Fixed camera only. Enter the measured probe offset in mm along link6 +Z from the TCP. Touch corners 0, 2, 5, 3. | Touch 1 and 4 at different wrist angles. **Check board position** only detects relative motion between camera and board. |

Review the residuals before **Apply**. Applying a result updates that camera's `calibration` in
`config/camera.yaml`. Review the Git diff before sharing a station profile. Uncalibrated views store
null extrinsics. The [frame conventions](../src/README.md#calibration) distinguish the physical camera
from the upright recorded view. The procedure leaves joint zero offsets unchanged.

## 5. Check a recording

1. With an active control program, enter a dataset name and a separate task in **Live**.
   Choose **Record episode**, then **Save episode**.
2. Keep the cameras and controller running until the recorder returns to `idle`.
   Confirm the episode count increased and the error field is empty.
3. In **Replay**, select the dataset and episode. Inspect all three videos, depth, camera parameters
   and the measured pose. Use [the sensor reader](../data_collection/README.md#sensor-history)
   for the complete servo history between frames.
4. When the station is idle, run `scripts/station.sh stop`. The recorder finishes before the cameras stop.

If the count does not increase, inspect the recorder error and journal. Finalization waits for queued
writes and video encoders. See [recording measurements](MEASUREMENTS.md#concurrent-recording-and-inference).
