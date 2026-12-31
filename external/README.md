# External sources

Third-party source code on the local disk. Tracked: `agx_arm_urdf/`, `pyAgxArm/`, `OrbbecSDK/`, `sources.json`
and this file. Not tracked: the checkouts `openpi/` and `lerobot/`, which `python -m install.sources` clones
at the revisions of `sources.json`. A local change exists only as a patch file under `install/patches/`,
named in `sources.json`. The upstream revisions of `pyAgxArm/` and `OrbbecSDK/` were not recorded; the tracked
files are the reference for these two. Keep upstream files and licenses unchanged otherwise. Weights are not kept here: they
are in `weights/`.

| Path | Purpose | Local change |
| --- | --- | --- |
| `agx_arm_urdf/piper_x/` | Arm and gripper model (URDF, meshes) of kinematics and collision checks (tracked) | None |
| `pyAgxArm/` | Arm SDK on CAN (tracked); installed by `install/setup.sh` | None |
| `OrbbecSDK/` | Camera SDK library and USB rule of `src.camera` (tracked) | None |
| `openpi/` | Only its client package: the WebSocket transport between a policy server and its client | None |
| `lerobot/` | Dataset format of the recorder and the export; the pi0.5 and LaWAM policies, their trainer and processors (`bench/`) | `lerobot-lawam-stop-on-oom.patch`, `lerobot-pi05-initial-dtype.patch`, `lerobot-pi05-load-errors.patch`, `lerobot-streaming-episode.patch` |

The π0.5 loader propagates missing or incompatible base weights. A failed load must stop training or serving before any predictions are used.

The streaming patch wakes idle encoders on cancellation and waits for every video to close before publishing an episode.
