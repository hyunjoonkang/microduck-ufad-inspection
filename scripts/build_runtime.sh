#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec docker build -f "$ROOT/docker/runtime.Dockerfile" -t "${UFAD_SIM_IMAGE:-microduck-ufad:runtime}" "$ROOT" "$@"
