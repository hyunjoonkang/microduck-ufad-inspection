# Runtime implementation notes

The released runtime performs acquisition only. Mobile B keeps the original
visit-order heuristic, Nav2 configuration, Pollen v8 policy, head aiming, fresh
RGB capture, pose evidence, timeouts and return-to-home sequence. The old
coordinate-based classifier and its inference-worker container are not started.
Run the RGB detector/classifier separately on the resulting saved images.
Historical mission timings included the previous inference calls, so a fresh
acquisition-only run is not expected to reproduce those wall times exactly.

## Local environment build

```bash
bash scripts/build_runtime.sh
```

This builds `microduck-ufad:runtime` for Linux x86-64 using the original Pixi
lockfile (Jazzy / Python 3.12 / BAM) and fixed source revisions:

- ROS port: `Arjunros/microduck_ros2@c967f5cc6616de1efa507108306164747f05597b`
- Robot assets: `pollen-robotics/microduck_rl@bae39f5900b318f7e87fc485c30a31213cfa14eb`
- Pollen policies: Hugging Face `pollen-robotics/microduck-policies@665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448`
- Pixi: `0.84.2`

The upstream ROS-port repository is Apache-2.0. Robot meshes and policies have
separate terms; its Dockerfile explicitly warns against publishing the built
image. This repository provides a local build recipe, not a public container
image containing those assets. See THIRD_PARTY_NOTICES.md.

`UFAD_SIM_IMAGE` can select an existing compatible local image. The launcher
records its actual content ID. Nav2 and simulator-marker patch SHA checks remain
in force. The marker patch disables visualization traffic in headless mode and
publishes static geometry separately in GUI mode.

## Mobile B

```bash
bash scripts/ufad_final_run.sh \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --count 25 --method B --out runs/bent25_B
```

Add `--gui` to observe RViz on a local X11 display. By default it is headless.
There is a single-host dynamic-mission lock and an allocated ROS domain to avoid
mixing concurrent robot trials. Output directories must be new and below
`runs/`. Ctrl+C/SIGTERM stops only the containers created for that run.
`mission.json` changes during execution; `result.json` contains canonical rows
and is finalized on exit. Failure and missing photographs remain in the target
count. Timeouts are wall-clock seconds (default 180 per goal and return).

For a non-benchmark smoke trial, replace `--count 25` with `--targets P001`.
The result is explicitly marked `subset_smoke: true`.

## Fixed camera acquisition

```bash
bash scripts/ufad_final_camera.sh \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --camera-plan config/cameras/I100_bent_04_facilities_01_camera_plan.json \
  --arm A4 --count 100 --out runs/bent_A4
```

A0/A1/A2/A4 use the frozen installation plans and common 640×360 / 45° optics.
The camera housing remains at its installation position and rotates toward each
specified target. Each target receives one RGB frame. N25/N50 are subsets of the
N100 acquisition, rather than repeated samples. Geometry is used to select and
aim cameras, not to crop images or decide the RGB model output. Pose evidence is
retained for the separate offline target-identity audit.

## Included scene sources

The three final manifest/world/map/texture sets are ready to run. Regenerate them
without changing released inputs:

```bash
python scripts/regenerate_scenes.py --out runs/regenerated_scenes
```

The regenerated manifests, MJCF/world files and maps were verified byte-for-byte
against all three bundled scenes. Base Bent/Mixed
geometry and procedural texture sources are included for regeneration. The
base-layout helper lives in `simulation/irregular_ufad`, facilities generation in
`simulation/variants/facilities_01`, and the no-cable derivation removes only the
18 designated cable geoms. The directory name `scaled_ufad/assets` denotes
shared procedural textures, not a dependency on historical S25 experiments.

Some frozen manifests retain historical development metadata; it is provenance,
not a claim that the current training/evaluation constitutes a held-out field
benchmark. Regenerating a manifest can invalidate the recorded camera-plan hash;
use frozen released inputs for direct procedural reproduction.
