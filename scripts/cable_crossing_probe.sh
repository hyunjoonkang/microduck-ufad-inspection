#!/usr/bin/env bash
# Independent Pollen v8/BAM walking probe. --gui opens the *live* MuJoCo state.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${UFAD_PROBE_IMAGE:-${UFAD_SIM_IMAGE:-microduck-ufad:runtime}}
IMAGE_ID=$(docker image inspect "$IMAGE" --format '{{.Id}}')
RUN_ID=${PROBE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
OUT="$ROOT/runs/cable_crossing_probe/$RUN_ID"
case "$RUN_ID" in
  /*|*..*) echo "PROBE_RUN_ID must be a relative run name without '..'" >&2; exit 2 ;;
esac
if [[ -e "$OUT/result.json" ]]; then
  echo "Refusing to overwrite completed probe: $OUT" >&2; exit 2
fi
mkdir -p "$OUT"
GUI=false
for arg in "$@"; do
  if [[ "$arg" == "--gui" ]]; then GUI=true; fi
done
DOCKER_GUI_ARGS=(-e MUJOCO_GL=egl)
if [[ "$GUI" == true ]]; then
  DOCKER_GUI_ARGS=()
  if [[ -n "${DISPLAY:-}" ]]; then
    X_DISPLAY=$DISPLAY
  else
    shopt -s nullglob
    sockets=(/tmp/.X11-unix/X[0-9]*)
    shopt -u nullglob
    if [[ ${#sockets[@]} -ne 1 ]]; then
      echo "Set DISPLAY to the local Ubuntu monitor (e.g. DISPLAY=:1)." >&2
      exit 1
    fi
    X_DISPLAY=":${sockets[0]##*/X}"
  fi
  DOCKER_GUI_ARGS=(-e "DISPLAY=$X_DISPLAY" -e LIBGL_ALWAYS_SOFTWARE=1
                   -v /tmp/.X11-unix:/tmp/.X11-unix)
  echo "Opening live MuJoCo 3D GUI on $X_DISPLAY; move viewpoint with mouse, P pause, R reset, Q close."
fi
echo "Evidence: $OUT"
docker run --rm --init --shm-size=1g --network none \
  -e "PROBE_UID=$(id -u)" -e "PROBE_GID=$(id -g)" \
  -e "PROBE_IMAGE=$IMAGE" -e "PROBE_IMAGE_ID=$IMAGE_ID" \
  "${DOCKER_GUI_ARGS[@]}" -v "$ROOT:/workspace/TermProject" \
  --entrypoint /bin/bash "$IMAGE" -lc '
    set -euo pipefail
    PY=/microduck_ros2/.pixi/envs/ci/bin/python
    SCRIPT=/workspace/TermProject/simulation/cable_crossing_probe/probe.py
    "$PY" "$SCRIPT" --mode prepare "$@"
    GUI_HOME="/tmp/cable-probe-${PROBE_UID}"
    mkdir -p "$GUI_HOME/runtime"
    chown -R "$PROBE_UID:$PROBE_GID" "$GUI_HOME"
    chmod 700 "$GUI_HOME/runtime"
    exec setpriv --reuid "$PROBE_UID" --regid "$PROBE_GID" --clear-groups \
      env HOME="$GUI_HOME" XDG_RUNTIME_DIR="$GUI_HOME/runtime" \
      "$PY" "$SCRIPT" --mode run "$@"
  ' bash "$@" --out "/workspace/TermProject/runs/cable_crossing_probe/$RUN_ID"
