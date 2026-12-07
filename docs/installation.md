# Installation

## Environment

The simulation path targets **Linux x86-64 with Docker**. The local Docker recipe uses Ubuntu 24.04 and a locked Pixi environment for ROS 2 Jazzy, Nav2, MuJoCo and the robot integration. Host Python 3.10 or newer is used for launchers and offline analysis.

The build downloads several large dependencies, including the robot model and walking policy. A GPU is optional for image inference; rendering and model training are substantially faster with suitable GPU support. Do not compare elapsed wall times across different hardware as if the execution environment were identical.

## 1. Install host tools

On Debian/Ubuntu, install the host prerequisites if missing (`python3`, `python3-venv`, `python3-pip`, `git` and Docker). In particular, `python3 -m venv` requires the OS `python3-venv` package; a minimal Python installation may omit it.

From this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,vision]'
```

The vision extra fixes Ultralytics at 8.4.215. The recorded training environment used PyTorch 2.7.1 with CUDA 12.8. A host installation may select a different PyTorch build; record that difference if retraining. The frozen weights are used for the published assessment procedure.

For the controlled CPU inference environment used by `scripts/vision.sh`, build the separate image:

```bash
docker build -f docker/Dockerfile.vision -t microduck-ufad:vision .
```

The optional GPU training recipe is `docker/Dockerfile.vision-gpu`. GPU execution also requires a compatible NVIDIA driver and container runtime; the CPU image is sufficient to replay the frozen models. `UFAD_VISION_IMAGE` selects another explicitly recorded vision image.

## 2. Build the simulation runtime locally

```bash
bash scripts/build_runtime.sh
```

The default image tag is `microduck-ufad:runtime`. The recipe fetches:

| Dependency | Fixed revision |
|---|---|
| Community `microduck_ros2` | `c967f5cc6616de1efa507108306164747f05597b` |
| Pollen `microduck_rl` | `bae39f5900b318f7e87fc485c30a31213cfa14eb` |
| Pollen walking-policy set | `665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448` |
| Python/ROS packages | `docker/pixi.lock` |

Robot meshes are obtained from the original publisher. The image includes assets with non-commercial terms; follow the upstream guidance to keep this built image local rather than publish it to a public registry. See [third-party notices](../THIRD_PARTY_NOTICES.md).

An already built compatible runtime can be selected with `UFAD_SIM_IMAGE`. This changes the recorded image digest and must be disclosed in a reproduction report. The isolated cable launcher has its own `UFAD_PROBE_IMAGE` override.

## 3. Install and verify the frozen RGB models

The code repository excludes `.pt` model bytes. The [v1.0.0 Release](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/tag/v1.0.0) supplies the frozen detector and classifier under AGPL-3.0-only. Download and install them with archive and per-model checksum verification:

```bash
python scripts/download_models.py
```

For an offline download, use `python scripts/download_models.py --bundle /path/to/ufad-rgb-seed106-models.tar.gz`. To install already extracted model files, use:

```bash
python scripts/model_assets.py --from-dir /path/to/model-assets
python scripts/model_assets.py
```

The installer verifies hashes before copying into:

```text
models/rgb_seed106/detector.pt
models/rgb_seed106/classifier.pt
```

The expected hashes, source checkpoints and training metadata are in [`config/vision/model_manifest.json`](../config/vision/model_manifest.json). The frozen decision policy is [`config/vision/policy_seed106.json`](../config/vision/policy_seed106.json). Models and generated output remain ignored by Git.

The [model bundle](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/download/v1.0.0/ufad-rgb-seed106-models.tar.gz) includes both weights, the frozen policy, model card, AGPL license, training recipe and dataset metadata. Its SHA-256 is `02c2fbca0784e486507992efb2891d1256dba7363d981d3010810c76f4f3a9d9`. The downloader verifies this archive hash and both individual model hashes.

## 4. Check the installation

```bash
python -m pytest
bash scripts/ufad_final_run.sh --help
bash scripts/ufad_final_camera.sh --help
python -m evaluation.rgb.replay --help
```

Passing lightweight tests does not validate a complete robot mission. Use the [reproduction guide](reproduction.md) for actual capture and assessment; use [validation](validation.md) to distinguish tested paths from remaining work.

## Outputs and isolation

Use a fresh directory beneath `runs/` for every acquisition. The launchers mount source code read-only into disposable containers and write outputs into the selected run directory. They do not require access to an older development checkout. The default run is headless; `--gui` enables the mobile runner's visualization when a working display is available.
