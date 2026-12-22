#!/usr/bin/env bash
# PiPER-X station services as systemd user units; no command here moves the arm.
#   scripts/station.sh start                      the whole station: cameras, recorder and page
#   scripts/station.sh start cameras              one worker per camera of config/camera.yaml
#   scripts/station.sh start recorder             episode recording service (records only with fresh cameras
#                                                 and arm feedback)
#   scripts/station.sh start page                 station page on port 5001: camera views, calibration,
#                                                 recording and arm status
#   scripts/station.sh stop [cameras|recorder|page] | status
# Each component also starts alone. Stopping the recorder waits until the save of an open episode ends or fails.
# The arm is not a station service: the program that moves it (collection, a served model) drives it itself.
# Units run from this checkout in Conda `socialarm` and are named socialarm-*.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-status}"
CONDA_EXE="${CONDA_EXE:-$(command -v conda || echo "$HOME/miniconda3/bin/conda")}"
# The environment lies beside the conda executable (BASE/bin/conda, BASE/envs/NAME). Conda itself is not
# run here: in a shell with the station environment active, its PYTHONPATH breaks conda's own Python.
ENVS="$(dirname -- "$(dirname -- "$CONDA_EXE")")/envs"
SOCIALARM_PREFIX="${SOCIALARM_CONDA_PREFIX:-$ENVS/socialarm}"
# The cameras are the keys of config/camera.yaml cameras; camera ID runs as unit socialarm-camera-ID.
CAMERA_IDS="$(cd "$ROOT" && "$SOCIALARM_PREFIX/bin/python" -c \
  'from src.utils.config import load; print(*load("camera")["cameras"])')"
read -ra CAMERA_IDS <<<"$CAMERA_IDS"
CAMERA_UNITS=("${CAMERA_IDS[@]/#/socialarm-camera-}")
RECORDER_UNITS=(socialarm-recorder)
PAGE_UNITS=(socialarm-page)
UNITS=("${CAMERA_UNITS[@]}" "${RECORDER_UNITS[@]}" "${PAGE_UNITS[@]}")

# Start "python -m MODULE ARGS" once as transient unit $1 inside the station environment.
run_unit() {
  local unit="$1"
  shift
  if systemctl --user is-active --quiet "$unit"; then
    return 0
  fi
  local env=(--setenv=UNIT_CONDA_PREFIX="$SOCIALARM_PREFIX" --setenv=CONDA_EXE="$CONDA_EXE"
             --setenv=MUJOCO_GL=egl)
  local stop=(--property=TimeoutStopSec=8)
  if [[ "$unit" == socialarm-recorder ]]; then
    # SIGINT to the main process only, as the video encoders die of it. No limit: a 50 s episode took 11 s to save.
    stop=(--property=TimeoutStopSec=infinity --property=KillMode=mixed)
  fi
  systemd-run --user --unit="$unit" --collect --property=Restart=on-failure --property=RestartSec=3 \
    "${stop[@]}" --property=KillSignal=SIGINT --working-directory="$ROOT" "${env[@]}" \
    /bin/bash -c 'eval "$("$CONDA_EXE" shell.bash activate "$UNIT_CONDA_PREFIX")" && exec python3 -m "$@"' \
    socialarm "$@"
}

# Stop the loaded units among the arguments.
stop_units() {
  local loaded=() unit
  for unit in "$@"; do
    if [[ "$(systemctl --user show "$unit" --property=LoadState --value)" == loaded ]]; then
      loaded+=("$unit")
    fi
  done
  if [[ ${#loaded[@]} -gt 0 ]]; then
    systemctl --user stop "${loaded[@]}"
  fi
}

start_cameras() {
  local camera
  for camera in "${CAMERA_IDS[@]}"; do
    run_unit "socialarm-camera-$camera" src.camera.camera_worker --camera "$camera"
  done
}

start_page() {
  run_unit socialarm-page webpage.station.app
}

start_recorder() {
  run_unit socialarm-recorder scripts.data_collection.recorder
}

usage() {
  echo 'Usage: scripts/station.sh start [cameras|recorder|page]' >&2
  echo '       scripts/station.sh stop [cameras|recorder|page] | status' >&2
  exit 2
}

case "$ACTION" in
  start)
    case "${2:-all}" in
      all)
        start_cameras
        start_recorder
        start_page
        ;;
      cameras)
        start_cameras
        ;;
      recorder)
        start_recorder
        ;;
      page)
        start_page
        ;;
      *)
        usage
        ;;
    esac
    ;;
  stop)
    case "${2:-all}" in
      all)
        stop_units "${RECORDER_UNITS[@]}"  # First: an open episode needs the cameras until its last frame.
        stop_units "${CAMERA_UNITS[@]}" "${PAGE_UNITS[@]}"
        ;;
      cameras) stop_units "${CAMERA_UNITS[@]}" ;;
      recorder) stop_units "${RECORDER_UNITS[@]}" ;;
      page) stop_units "${PAGE_UNITS[@]}" ;;
      *) usage ;;
    esac
    ;;
  status)
    for unit in "${UNITS[@]}"; do
      printf '  %-36s %s\n' "$unit" "$(systemctl --user show "$unit" --property=ActiveState --value)"
    done
    ;;
  *)
    usage
    ;;
esac
