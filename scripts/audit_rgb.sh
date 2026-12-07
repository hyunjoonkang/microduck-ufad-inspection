#!/usr/bin/env bash
# Target identity is audited offline with saved simulation state, never fed to YOLO.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/runs"
exec docker run --rm --init --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e MUJOCO_GL=egl -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$ROOT:/work:ro" -v "$ROOT/runs:/work/runs:rw" -w /work \
  "${UFAD_SIM_IMAGE:-microduck-ufad:runtime}" \
  /microduck_ros2/.pixi/envs/ci/bin/python -m evaluation.rgb.identity "$@"
