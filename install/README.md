# Installation

Run the commands below from the repository root on Linux. One Conda environment covers control,
recording, the station page and both model backends. The mock tests need neither camera serials
nor model weights.

## Environment

| Environment | Contents |
| --- | --- |
| `piperx-infra` | Python 3.12, NumPy 2.2, Conda headless OpenCV 4.13, Torch 2.11 cu128, MuJoCo 3.3.7, the arm SDK, LeRobot 0.6.2 |

```bash
bash install/setup.sh --create-env           # create piperx-infra, install its packages and the sources
conda activate piperx-infra
python -m install.check_environment          # URDF, camera SDK, Python, pip pins, Torch/OpenCV, CUDA
```

`environment-piperx-infra.yaml` lists direct dependencies only. `setup.sh` creates the Conda section with its own
channels (no configured default channels), installs the pip section, and installs from local source:
`external/pyAgxArm`, the OpenPI client of `external/openpi` and `external/lerobot` (editable, without its
declared dependencies). `python -m install.sources`, which `setup.sh` runs, clones `external/openpi` and
`external/lerobot` at the revisions of `external/sources.json` when they are absent and applies the patches of
`install/patches/` that are not applied yet. Add packages to an existing environment with
`bash install/setup.sh --install-packages`.

`check_environment` compares the `==` pins of the pip section only. It does not look at the Conda packages'
versions, the packages installed from local source, or the checkouts. `python -m install.sources` checks the
checkouts: it stops when one is at another revision than `sources.json` records, and applies missing patches.
Install `ruff` separately for development checks.

## Data and weights

For a fresh checkout, verify the data drive mount first. The two links are local and ignored by Git.
Use these commands once, with the drive mounted and the repository root as the working directory.

```bash
findmnt -T ~/hdd1
mkdir -p ~/hdd1/PiperX-Infra/{datasets/{original,refined},weights}
ln -sT ~/hdd1/PiperX-Infra/datasets datasets
ln -sT ~/hdd1/PiperX-Infra/weights weights
```

For camera capture, follow the [hardware guide](../docs/Hardware.md) to set up the local
serial file, USB permissions and SocketCAN. Model weights are only needed for training and inference.

### Model weights

```bash
python -m install.weights                    # about 26 GB
```

`install.weights` needs the data drive. It downloads the
pinned releases of `config/bench.yaml` into `weights/huggingface`, links them as `weights/pi05_base` and
`weights/lawam_libero` with a `source.json`, and builds `weights/paligemma_tokenizer` from the public
SentencePiece model (the Hugging Face repository of that tokenizer is gated), checking its token ids against
SentencePiece. The relative link `weights/qwen3_vl` exposes the pinned Qwen snapshot to LaWAM for
training and serving. Keep the checkpoint, its run directory and the base it references together.
Run `python -m install.sources` after updating the checkout to apply the recorded LeRobot patches.

## Runtime notes

`pip check` reports intentional gaps: the OpenPI client's NumPy < 2 pin, and LeRobot's `cmake`, `filelock < 4`
and `packaging < 26`.

Any program that imports both OpenCV and LeRobot must import OpenCV first: Conda's OpenCV and pip's Pillow
each bring a JPEG library, and the process must load Conda's first. The entries in `scripts/` and
`bench/trainer.py` do so.

`torchcodec` is installed but does not load in this environment (no FFmpeg shared libraries); LeRobot then
decodes dataset videos with PyAV.
