# Third-party software and asset notices

This repository combines project-written inspection tools with separately licensed upstream software and assets. It does not place all dependencies, weights or rendered media under a single project license.

## Included derivatives and retained notices

The simulation integration derives from the community [`Arjunros/microduck_ros2`](https://github.com/Arjunros/microduck_ros2) project. Its source is Apache-2.0; its upstream notice identifies copyright 2026 Arjun and explains the Pollen-derived observation/control conventions and BAM setup. The upstream [LICENSE](docs/licenses/microduck_ros2.LICENSE) and [NOTICE](docs/licenses/microduck_ros2.NOTICE) are retained unmodified.

The included `simulation/pre75_overlay/engine.py` and `sim_node.py` are modified derivatives of that ROS integration. Local changes include UFAD scene selection, simulator state and capture support, inspection-specific launch behavior, and visualization traffic handling. These changes are not an upstream Pollen Robotics release. The community ROS integration is not affiliated with or endorsed by Pollen Robotics.

## Software and model inventory

| Component | Use in this project | Upstream terms / handling |
|---|---|---|
| `microduck_ros2` | ROS simulation, policy and Nav2 integration | Apache-2.0; source revision pinned in `docker/runtime.Dockerfile`; retained notices above |
| [Pollen Microduck RL](https://github.com/pollen-robotics/microduck_rl) | Robot description and policy conventions | Apache-2.0 for code and MJCF descriptions; STL meshes have separate terms |
| [Microduck robot meshes](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md) | Rendering and contact model assets | CC BY-NC-SA 4.0, copyright Pollen Robotics; fetched by the local build, not vendored as robot meshes |
| [Pollen policy set](https://huggingface.co/pollen-robotics/microduck-policies) | Frozen v8 ONNX locomotion policy | Upstream model card identifies Apache-2.0; obtain the pinned policy revision from the original publisher and retain its metadata |
| [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | YOLO detection and classification | AGPL-3.0 source; upstream also offers separate commercial licensing. Do not describe the library or derived weight package as MIT-licensed |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics and rendering | Apache-2.0 upstream project; installed through the runtime environment |
| [BAM](https://github.com/Rhoban/bam) | Actuator dynamics | External dependency pinned by the runtime environment; retain upstream terms when packaging |
| [ROS 2](https://docs.ros.org/en/jazzy/) and [Nav2](https://github.com/ros-navigation/navigation2) | Middleware, planning and control | Package-specific upstream licenses; installed through the locked environment |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Walking-policy inference | External dependency; retain its upstream license when redistributing binaries |
| [PyTorch](https://github.com/pytorch/pytorch) | Detector/classifier training and inference | External dependency; retain its upstream license when redistributing binaries |

The local runtime build downloads robot assets and policies from their publishers. Upstream `microduck_ros2` documents that an image containing the non-commercial meshes should be kept local. The source repository therefore provides a build recipe, not a publicly redistributed prebuilt image containing those assets.

## Rendered media

Microduck geometry visible in `docs/assets/preview.png`, `docs/assets/architecture.png` and the project video is by **Pollen Robotics**, from [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl). The mesh license is [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/). Renders incorporating that model retain this attribution and the applicable non-commercial/share-alike terms. The project adds UFAD facilities, layouts, camera framing and explanatory graphics; it does not claim authorship of the robot model. The copied documentation images have not been altered in this release preparation.

Software logos and product names in the architecture figure identify components used. They do not imply endorsement or ownership of trademarks.

## Project-owned code and release assets

The public source package is currently a release candidate. The project owner still needs to select and record the license for original project code and documentation before publication. No blanket permissive grant is implied by the presence of this inventory or by a dependency's license.

Frozen detector/classifier weights, generated training images and the project video are excluded from Git. Their distribution must preserve the relevant upstream model/asset terms. A separate archive or download URL is not evidence that all contents have identical licensing.

## Documentation design references

The README organization was informed by the project/video/quick-start layout of [ASAP](https://github.com/LeCAR-Lab/ASAP), the staged training/deployment documentation of [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym), and the per-asset attribution practice of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Their code, figures and branding are not copied into this repository.
