#!/usr/bin/env bash
# Run a Python module in the independent vision image.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/runs"
exec docker run --rm --init --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/ultralytics -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$ROOT:/work:ro" -v "$ROOT/runs:/work/runs:rw" -w /work \
  --entrypoint python "${UFAD_VISION_IMAGE:-microduck-ufad:vision}" -m "$@"
