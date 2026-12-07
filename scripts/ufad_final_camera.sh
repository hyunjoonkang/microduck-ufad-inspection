#!/usr/bin/env bash
# Static matched-optics RGB acquisition. Run the RGB assessment CLI afterwards.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SIM_IMAGE=${UFAD_SIM_IMAGE:-microduck-ufad:runtime}
MANIFEST= PLAN= ARM= COUNT= OUT=
while (($#)); do
  case "$1" in
    --manifest) MANIFEST=$2;shift 2;;
    --camera-plan) PLAN=$2;shift 2;;
    --arm) ARM=$2;shift 2;;
    --count) COUNT=$2;shift 2;;
    --out) OUT=$2;shift 2;;
    --help|-h) echo 'Usage: scripts/ufad_final_camera.sh --manifest PATH --camera-plan PATH --arm A0|A1|A2|A4 --count 25|50|100 --out runs/NEW_DIR'; exit 0;;
    *) echo "Unknown argument: $1" >&2;exit 2;;
  esac
done
[[ -n "$MANIFEST" && -n "$PLAN" && -n "$ARM" && -n "$COUNT" && -n "$OUT" ]] || { echo 'Use --help for usage' >&2;exit 2; }
cd "$ROOT"
MANIFEST=$(realpath -- "$MANIFEST"); PLAN=$(realpath -- "$PLAN"); OUT=$(realpath -m -- "$OUT")
for path in "$MANIFEST" "$PLAN";do
 [[ "$path" == "$ROOT/"* && -f "$path" ]] || { echo "Input must be a file inside project: $path" >&2;exit 2; }
done
[[ "$OUT" == "$ROOT/runs/"* ]] || { echo 'Output must be below project runs/' >&2;exit 2; }
[[ ! -e "$OUT" ]] || { echo "Output must not already exist: $OUT" >&2;exit 2; }
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$SIM_IMAGE")
mkdir -p -- "$OUT"
NAME="ufad-fixed-camera-$$"
cleanup(){ docker stop -t 3 "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM
echo "Fixed RGB acquisition arm=$ARM count=$COUNT output=$OUT"
docker run --rm --name "$NAME" --network none --user "$(id -u):$(id -g)" \
 -e MUJOCO_GL=egl -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e UFAD_TRIAL_ID="$(basename -- "$OUT")" \
 -v "$ROOT:/work:ro" -v "$OUT:/results:rw" -w /work "$SIM_IMAGE" \
 /microduck_ros2/.pixi/envs/ci/bin/python -m evaluation.final_camera.render \
 --manifest "/work/${MANIFEST#"$ROOT/"}" --camera-plan "/work/${PLAN#"$ROOT/"}" \
 --arm "$ARM" --count "$COUNT" --out /results --image-id "$IMAGE_ID"
echo "Acquisition complete: $OUT/result.json (RGB assessment pending)"
