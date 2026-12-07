#!/usr/bin/env bash
set -euo pipefail
ROBOT_DIR=/opt/microduck_rl/src/mjlab_microduck/robot/microduck
cp -a /scaled_scene/. "$ROBOT_DIR/"
cd /microduck_ros2
set +u
source .ws/install/setup.bash
set -u
/microduck_ros2/.pixi/envs/ci/bin/python /work/ufad_marker_runtime.py \
  --mode "${UFAD_MARKER_MODE:?marker mode required}" --report /results/marker_runtime.json
exec runuser -u ubuntu -- env HOME=/tmp/ufad-final-gui XDG_RUNTIME_DIR=/tmp/ufad-final-gui/runtime \
  pixi run -e ci nav rviz:=false scene:="$ROBOT_DIR/scene.xml" map:=/results/map.yaml nav_params:=/results/nav2_used.yaml
