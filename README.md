<div align="center">

# Microduck UFAD Inspection

**Mobile robot inspection beneath data center raised floors**

A simulation proof of concept for navigating to wall penetrations, capturing evidence, and assessing visible finishing condition.

[Overview](#overview) · [Installation](docs/installation.md) · [Reproduce](docs/reproduction.md) · [Training](docs/training.md) · [Video](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/download/v1.0.0/microduck-ufad-demo.mp4) · [Models](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/download/v1.0.0/ufad-rgb-seed106-models.tar.gz) · [Release](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/tag/v1.0.0)

[![A data-center cutaway reveals Microduck working beneath the raised floor](docs/assets/preview.png)](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/download/v1.0.0/microduck-ufad-demo.mp4)

*120-second project video — [download MP4](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/download/v1.0.0/microduck-ufad-demo.mp4) · [credits and license](docs/media.md)*

</div>

## Overview

This project studies whether a small mobile robot can obtain useful inspection views in a confined raised-floor space. It connects scene generation, known-target mission planning, legged locomotion, camera control and image-based state assessment. Fixed cameras provide a comparison of observation position; cable-crossing tests examine a locomotion constraint.

- **Two facility layouts:** Bent and Mixed, with a matched Bent cable/no-cable comparison.
- **Nested inspection sets:** 25, 50 or 100 targets in the same physical facility.
- **Fixed and mobile observation:** A0/A1/A2/A4 fixed-camera configurations and mobile robot B.
- **One RGB assessment pipeline:** full image → detected bounding box → crop → `sealed` / `missing`, or `hold` when evidence is insufficient.
- **Traceable evaluation:** target identity, state, missed captures, mission timing, distance and return status remain separate.

The repository contains source code, final configurations and reproduction procedures. Historical experiment photos, logs and result folders are not part of the source release. Trained weights and the video are separate assets; their hashes and setup are documented. See the [validation record](docs/validation.md) for checks actually completed for this release.

## System

![System architecture and sensor feedback](docs/assets/architecture.png)

The mission runner orders capture poses with nearest-neighbor initialization and 2-opt refinement. Nav2 plans and follows each obstacle-aware segment. A Pollen walking policy translates velocity commands into joint targets, while MuJoCo and BAM simulate motion and contact. The robot stops, aims and saves RGB images; fixed-camera images enter the same offline detector/classifier.

Navigation uses **simulation ground-truth pose**. Image inference uses **RGB only**; coordinates and ground truth are reserved for acquisition and separate evaluation. This release does not use AMCL/SLAM or a detector-driven online navigation loop. Read the [component and signal guide](docs/architecture.md).

| Bent | Mixed |
|---|---|
| ![Bent plan](docs/assets/bent.png) | ![Mixed plan](docs/assets/mixed.png) |
| Bent layout, with and without cables | Mixed layout, with cables |

Green dots are inspection targets. Black areas are walls/enclosed obstacles, gray elements are equipment, and purple segments show cables. [Scene dimensions and N25/N50/N100](docs/scenes.md).

## Quick start

Use Linux x86-64 with Docker for simulation. On Ubuntu, install `python3-venv` if it is missing. Clone the source first:

```bash
git clone https://github.com/hyunjoonkang/microduck-ufad-inspection.git
cd microduck-ufad-inspection
```

Install the tools and build the local images:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
bash scripts/build_runtime.sh
docker build -f docker/Dockerfile.vision -t microduck-ufad:vision .
```

The image is built locally from pinned upstream revisions. It downloads the robot and walking policy from their publishers. See [installation](docs/installation.md) for model assets, software versions and resource considerations.

Download the frozen models and verify their SHA-256 hashes:

```bash
python scripts/download_models.py
```

Run a headless Bent N25 mission:

```bash
bash scripts/ufad_final_run.sh \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --count 25 --method B \
  --out runs/bent25_B
```

This command captures images and writes mission records. It does not silently substitute an older image classifier. Once the frozen detector/classifier weights are installed, assess the saved images:

```bash
bash scripts/vision.sh evaluation.rgb.replay \
  --result runs/bent25_B/result.json \
  --detector models/rgb_seed106/detector.pt \
  --classifier models/rgb_seed106/classifier.pt \
  --policy-json config/vision/policy_seed106.json \
  --image-root runs/bent25_B/images \
  --out runs/bent25_B/rgb
```

Use a new output directory for each run. [Reproduction instructions](docs/reproduction.md) cover the full matrix, fixed-camera capture, independent target-identity checks, report generation and cable tests.

For the complete declared workflow, `python scripts/reproduce.py` prints the execution plan. Add `--stage acquire`, `--stage analyze`, or `--stage report` with `--execute` to run a stage in sequence.

## What is reproduced?

| Experiment | Procedure |
|---|---|
| Mobile inspection | Three scenes × N25/N50/N100 = nine B missions |
| Fixed observation | Four camera configurations × three scenes = twelve N100 acquisition sets; smaller sets reuse the corresponding images |
| A/B comparison | Three scenes × three target counts × five methods = 45 evaluation conditions |
| RGB module | Current-scene data generation, training from official checkpoints, frozen-policy inference and target/state evaluation |
| Cable sensitivity | Isolated height/start-position sweeps and consecutive-cable conditions |

Reproduction means rerunning the documented settings and evaluation procedure. Simulation trajectories and elapsed wall time can vary by platform. The final presentation used one mission per condition; it does not support uncertainty estimates from repeated trials. Exact historical table reconstruction additionally requires the original captured images, which are intentionally not included here.

Acquisition and RGB analysis are separate in this release. Historical mission times included earlier inline assessment calls, so newly measured acquisition times should be reported separately from offline analysis time. See the [timing boundary](docs/reproduction.md#1-acquire-the-nine-mobile-missions).

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/installation.md) | Local runtime build, Python tools, model verification |
| [Reproduction](docs/reproduction.md) | Acquisition → RGB inference → identity audit → reports |
| [Architecture](docs/architecture.md) | Inputs, outputs, control and sensor flow |
| [Scenes](docs/scenes.md) | Layouts, cables, equipment and nested targets |
| [Training](docs/training.md) | Current-scene rendering, spatial splits and model policy |
| [Cable probe](simulation/cable_crossing_probe/README.md) | Isolated locomotion test setup and commands |
| [Validation](docs/validation.md) | Completed checks and remaining verification |
| [Video](docs/media.md) | 120-second overview and visual attribution |

## Scope and limitations

This is a simulation feasibility study with a known map and predefined capture goals. It inspects one type of penetration and two synthetic visual states. A visible seal is not a measurement of airtightness or fire resistance. Current-scene training and repeated assets limit claims about unseen buildings, aging, low light or complex occlusion.

`hold` is an assessment outcome, not a third trained condition class. Unvisited or uncaptured targets remain in the evaluation denominator. A correct state prediction counts as a correct inspection only when the selected box also corresponds to the intended target.

## Credits and use

Built on [Microduck RL](https://github.com/pollen-robotics/microduck_rl), the community [Microduck ROS 2 integration](https://github.com/Arjunros/microduck_ros2), [ROS 2](https://docs.ros.org/en/jazzy/), [Nav2](https://docs.nav2.org/), [MuJoCo](https://github.com/google-deepmind/mujoco), [BAM](https://github.com/Rhoban/bam), [ONNX Runtime](https://github.com/microsoft/onnxruntime), and [Ultralytics](https://github.com/ultralytics/ultralytics).

Project-owned code and the fine-tuned YOLO weights are **[AGPL-3.0-only](LICENSE)**. Included Apache-2.0 components retain their notices. Documentation images and the video are **[CC BY-NC-SA 4.0](docs/licenses/CC-BY-NC-SA-4.0.txt)**, with credit to Pollen Robotics for the robot geometry. Robot meshes are downloaded separately for local use. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the file and asset boundaries.

Use [`CITATION.cff`](CITATION.cff) to cite the software, and acknowledge the upstream work used in your experiments.
