#!/usr/bin/env bash
# Build the PiperX-Infra Conda environment, or explicitly configure the CAN interface. The build starts no
# service and changes no system device.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == can ]]; then
    if [[ $# -gt 3 ]]; then
        printf 'Usage: bash install/setup.sh can [interface] [bitrate]\n' >&2
        exit 2
    fi
    interface="${2:-can0}"
    bitrate="${3:-1000000}"
    printf 'Configuring %s at %s bps...\n' "$interface" "$bitrate"
    sudo ip link set "$interface" down
    sudo ip link set "$interface" type can bitrate "$bitrate"
    sudo ip link set "$interface" up
    ip -details link show "$interface"
    exit 0
fi
install_packages=false
create_environment=false
environment=piperx-infra
while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-packages) install_packages=true ;;
        --create-env) create_environment=true; install_packages=true ;;
        --help)
            printf '%s\n' \
                'Usage: bash install/setup.sh [--create-env | --install-packages]' \
                '       bash install/setup.sh can [interface] [bitrate]' \
                '--create-env: create the YAML-named Conda environment, install packages and build.' \
                '--install-packages: install the pip packages and the local sources (arm SDK, OpenPI client, LeRobot).' \
                'Default: check the resources and the resulting runtime.' \
                'can: configure only the requested CAN interface using sudo; no build or package install.'
            exit 0
            ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done
# install/check_environment.py and the package step below read the same specification.
export PIPERX_INFRA_SPECIFICATION="$ROOT/install/environment-$environment.yaml"
if [[ ! -x "${CONDA_EXE:-}" ]]; then
    printf 'Initialize Conda in this terminal before running setup.sh.\n' >&2
    exit 1
fi
cd "$ROOT"
if [[ "$create_environment" == true ]]; then
    environment_name="$(sed -n 's/^name: //p' "$PIPERX_INFRA_SPECIFICATION")"
    # conda create --yes replaces an existing environment of the same name without asking.
    environments="$("$CONDA_EXE" env list)"
    if awk -v name="$environment_name" '$1 == name { found = 1 } END { exit !found }' <<< "$environments"; then
        printf 'Conda environment %s already exists. Activate it and use --install-packages, or remove it first.\n' \
            "$environment_name" >&2
        exit 1
    fi
    # Create from the YAML channels and Conda section only; configured default channels are not used.
    # The pip section is last and installs after creation.
    specification="$PIPERX_INFRA_SPECIFICATION"
    mapfile -t channels < <(sed -n '/^channels:$/,/^dependencies:$/s/^  - //p' "$specification" \
        | grep -vx nodefaults)
    mapfile -t packages < <(sed -n '/^dependencies:$/,/^  - pip:$/s/^  - //p' "$specification" \
        | grep -vx 'pip:')
    channel_arguments=()
    for channel in "${channels[@]}"; do
        channel_arguments+=(--channel "$channel")
    done
    "$CONDA_EXE" create --yes --name "$environment_name" --override-channels "${channel_arguments[@]}" \
        "${packages[@]}"
    set +u
    activation="$("$CONDA_EXE" shell.bash activate "$environment_name")"
    eval "$activation"
    set -u
fi
if [[ ! -d "${CONDA_PREFIX:-}/conda-meta" || "$(basename "$CONDA_PREFIX")" != "$environment" ]]; then
    printf 'Activate the Python 3.12 %s Conda environment before running setup.sh.\n' "$environment" >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
python -I -c 'import sys; assert sys.version_info[:2] == (3, 12), "Deployment requires Python 3.12"'
if [[ "$install_packages" == true ]]; then
    # The pip section of the specification; local sources follow, each without its declared dependencies.
    requirements="$(mktemp)"
    python -c 'import os, yaml; spec = yaml.safe_load(open(os.environ["PIPERX_INFRA_SPECIFICATION"])); print(*next(item["pip"] for item in spec["dependencies"] if isinstance(item, dict)), sep="\n")' > "$requirements"
    python -m pip install -r "$requirements"
    rm -f "$requirements"
    python -m pip install "$ROOT/external/pyAgxArm"
    # The OpenPI client pins NumPy < 2 and LeRobot names a pip OpenCV that would overwrite Conda's cv2;
    # pip check reports these gaps after this step. LeRobot is patched first (external/sources.json).
    python -m install.sources
    python -m pip install --no-deps -e "$ROOT/external/openpi/packages/openpi-client"
    python -m pip install --no-deps -e "$ROOT/external/lerobot"
fi
python -m install.check_environment
printf 'Deployment checks passed. No services started.\n'
