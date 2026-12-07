# Third-party software and asset notices

This repository combines project-written inspection tools with separately licensed upstream software and assets. It does not place all dependencies, weights or rendered media under a single project license.

## Release license map

| Material | License applied in this release |
|---|---|
| Project-owned Python/shell code, configuration, generated UFAD scene assets and textual docs | AGPL-3.0-only; [LICENSE](LICENSE), copyright 2026 Microduck UFAD project contributors |
| `simulation/pre75_overlay/{engine,sim_node}.py`, their modifications, and upstream reference scene | Apache-2.0; adjacent `.license` provenance files and retained upstream notices |
| Fine-tuned YOLO detector/classifier Release archive | AGPL-3.0-only; LICENSE and MODEL_CARD.md included in the archive |
| `docs/assets/*.png` and the 120-second MP4 | CC BY-NC-SA 4.0; [full license](docs/licenses/CC-BY-NC-SA-4.0.txt), Pollen Robotics robot attribution, project-team scene/layout/overlay contributions |
| Robot STL meshes / third-party software downloaded during build | Their upstream terms; not redistributed as project-owned assets |

The source software is released as an AGPL-3.0 work while Apache-2.0 portions retain their original notices. Separate visual media is not offered under the software license. Trademarks and software logos identify components and are not licensed as project-owned artwork.

## Included derivatives and retained notices

The simulation integration derives from the community [`Arjunros/microduck_ros2`](https://github.com/Arjunros/microduck_ros2) project. Its source is Apache-2.0; its upstream notice identifies copyright 2026 Arjun and explains the Pollen-derived observation/control conventions and BAM setup. The upstream [LICENSE](docs/licenses/microduck_ros2.LICENSE) and [NOTICE](docs/licenses/microduck_ros2.NOTICE) are retained unmodified.

The included `simulation/pre75_overlay/engine.py` and `sim_node.py` are modified derivatives of that ROS integration. Local changes include UFAD scene selection, simulator state and capture support, inspection-specific launch behavior, and visualization traffic handling. These changes are not an upstream Pollen Robotics release. The community ROS integration is not affiliated with or endorsed by Pollen Robotics.

## Software and model inventory

| Component | Use in this project | Upstream terms / handling |
|---|---|---|
| `microduck_ros2` | ROS simulation, policy and Nav2 integration | Apache-2.0; source revision pinned in `docker/runtime.Dockerfile`; retained notices above |
| [Pollen Microduck RL](https://github.com/pollen-robotics/microduck_rl) | Robot description and policy conventions | Apache-2.0 for code and MJCF descriptions; STL meshes have separate terms |
| [Microduck robot meshes](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md) | Rendering and contact model assets | CC BY-NC-SA 4.0, copyright Pollen Robotics; fetched by the local build, not vendored as robot meshes |
| [Pollen policy set](https://huggingface.co/pollen-robotics/microduck-policies) | Frozen v8 ONNX locomotion policy | [Pinned model card](docs/licenses/microduck-policy-card.md) identifies Apache-2.0; fetched from the publisher at revision `665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448` |
| [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | YOLO detection and classification | AGPL-3.0 source; upstream also offers separate commercial licensing. Do not describe the library or derived weight package as MIT-licensed |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics and rendering | Apache-2.0 upstream project; installed through the runtime environment |
| [BAM](https://github.com/Rhoban/bam) | Actuator dynamics | [Apache-2.0 at the pinned revision](https://github.com/Rhoban/bam/blob/62bd8ce12154340be97e06f7f41a0ca8f116d967/LICENSE); installed by the local build |
| [ROS 2](https://docs.ros.org/en/jazzy/) and [Nav2](https://github.com/ros-navigation/navigation2) | Middleware, planning and control | Package-specific upstream licenses; installed through the locked environment |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Walking-policy inference | MIT; installed by the local build, not bundled as a binary |
| [PyTorch](https://github.com/pytorch/pytorch) | Detector/classifier training and inference | BSD-style upstream license and included notices; installed from the publisher, not redistributed in the model bundle |

The local runtime build downloads robot assets and policies from their publishers. Upstream `microduck_ros2` documents that an image containing the non-commercial meshes should be kept local. The source repository therefore provides a build recipe, not a publicly redistributed prebuilt image containing those assets.

## Rendered media

Microduck geometry visible in `docs/assets/preview.png`, `docs/assets/architecture.png` and the project video is by **Pollen Robotics**, from [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl). The mesh license is [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/). Renders incorporating that model retain this attribution and the applicable non-commercial/share-alike terms. The project adds UFAD facilities, layouts, camera framing and explanatory graphics; it does not claim authorship of the robot model. The copied documentation images and MP4 have not been altered in this release preparation. The project team created the depicted UFAD scenes, data-center context, framing and explanatory overlays during the original video production.

Software logos and product names in the architecture figure identify components used. They do not imply endorsement or ownership of trademarks.

## Project-owned code and release assets

The project-owned code and text are released under AGPL-3.0-only. This follows the open-source option documented by [Ultralytics](https://www.ultralytics.com/license); the full source, rendering/training recipes, split metadata, inference policy and evaluation code are public. The standalone modified Apache integration files retain Apache-2.0.

Frozen detector/classifier weights and the video are distributed as [v1.0.0 Release assets](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/tag/v1.0.0), with checksums and accompanying notices. Training images and experiment records remain excluded from Git; the synthetic dataset generation code and frozen split/annotation metadata are provided. Model weights use AGPL-3.0-only; the video uses CC BY-NC-SA 4.0. The model archive includes a model card and license; the MP4 is accompanied by `MEDIA_LICENSE.txt`.

## Documentation design references

The README organization was informed by the project/video/quick-start layout of [ASAP](https://github.com/LeCAR-Lab/ASAP), the staged training/deployment documentation of [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym), and the per-asset attribution practice of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Their code, figures and branding are not copied into this repository.
