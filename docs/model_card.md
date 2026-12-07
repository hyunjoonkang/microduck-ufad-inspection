# Frozen RGB detector and state classifier — v1.0.0

This asset package contains the strict seed-106 models used by the final RGB-only inspection analysis:

| File | Model | SHA-256 |
|---|---|---|
| `detector.pt` | Ultralytics YOLO26n, one penetration-assembly class | `b419b3e112b520680195fda27a23ae67d153fc3b3f77c340f6cffc6ab418738d` |
| `classifier.pt` | Ultralytics YOLO26n-cls, missing/sealed | `984e9b7c12a68d297ffc1ca5493259bc7d6c053e3049e6e4a8af04fe68167c36` |

## Origin and license

Base models and framework: **Ultralytics**, YOLO26n and YOLO26n-cls, version 8.4.215, [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/v8.4.215/LICENSE). The Microduck UFAD project fine-tuned each official model independently for five epochs on current Bent/Mixed synthetic scenes. These modified weights are released under **AGPL-3.0-only** with the accompanying LICENSE. No Enterprise license is asserted.

Corresponding project source, dataset generation, training scripts, split metadata, configurations and inference policy are available at:
https://github.com/hyunjoonkang/microduck-ufad-inspection/tree/v1.0.0

The initial checkpoint names and hashes, training provenance and final weight hashes are in `model_manifest.json`. The bundle also includes the frozen policy, dataset annotation/split metadata and training recipe. General-purpose framework and upstream robot assets are obtained from their original publishers using the pinned build recipes; they are not bundled here. The runtime robot meshes and visual media have separate license terms and are not relicensed by this model package.

## Data and inference

Training uses only current Bent/Mixed synthetic scenes: 837 full RGB images split into 628 training, 115 validation and 94 test frames, with 817 eligible classifier crops. Physical wall zones define the splits, paired states remain together and exact image duplicates are removed. The source recipe reproduces the generation process; numerical training results can depend on platform and renderer.

Inference receives RGB pixels only: one-class detector → candidate selection → predicted padded crop → state classifier or `hold`. Target coordinates, camera poses, qpos and state truth are not decision inputs. The released policy uses detection confidence 0.35 and classification confidence 0.95. `hold` is a decision status, not a trained third class.

This is a same-scene synthetic proof of concept, not evidence of real-building accuracy or airtightness/fire-resistance performance. Stored mission photos can overlap training locations. Offline target-identity audits remain necessary: classifying the wrong penetration's state is not a correct inspection.

See the source repository's `docs/training.md`, `docs/reproduction.md` and `THIRD_PARTY_NOTICES.md` for the complete procedure and asset boundaries.
