# RGB detector and state classifier

The final system uses two independently fine-tuned models:

1. **YOLO26n detector:** one class, `penetration_assembly`.
2. **YOLO26n-cls classifier:** two states, `missing` and `sealed`.

The detector receives the full image. A selected predicted box is expanded by the configured margin and cropped for the classifier. `hold` is produced by candidate, quality or confidence checks; it is not a trained class. The old coordinate-projected crop pipeline and the older orange-seal training scene are outside this release.

## Current-scene synthetic data

The data generator copies the current Bent and Mixed scenes, changes the penetration state to sealed or missing, and renders multiple camera viewpoints. MuJoCo segmentation identifies the visible penetration assembly during **offline label generation**. Segmentation pixels yield bounding-box labels, and eligible crops yield classification examples.

Ground-truth segmentation and target coordinates are not inputs to the inference function. They are used to create supervised training data and separately score predictions.

| Split | Full RGB detector images | Classifier crops |
|---|---:|---:|
| Train | 628 | 610 |
| Validation | 115 | 113 |
| Test | 94 | 94 |
| Total | 837 | 817 |

The recorded dataset uses 6 m physical wall regions as split groups. Both states of a target stay in the same split, views exposing targets from different partitions are excluded, and byte-identical RGB duplicates are removed. The classifier has fewer samples because some rendered frames do not yield an eligible target crop. Repeated geometry and materials still create visual similarity between partitions; this is not a field-generalization benchmark.

The frozen metadata is [`config/vision/dataset_manifest.json`](../config/vision/dataset_manifest.json). Rendering choices and source manifests are listed in [`training_recipe.json`](../config/vision/training_recipe.json). A historical dataset name containing `current_bent_mixed_v2` refers to the second revision of this **current-scene dataset**, not the older scene-v2 appearance.

## Regenerate the dataset

Use the simulation runtime so that the robot model, camera renderer and scene dependencies are available. The output directory must be new. From the repository root:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e MUJOCO_GL=egl -e PYTHONPATH="$PWD" \
  -v "$PWD:$PWD" -w "$PWD" \
  microduck-ufad:runtime \
  /microduck_ros2/.pixi/envs/ci/bin/python \
  -m extensions.vision_rgb_v1.dataset \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --manifest config/variants/I100_mixed_05_facilities_01_manifest.json \
  --camera-plan I100_bent_04_facilities_01=config/cameras/I100_bent_04_facilities_01_camera_plan.json \
  --camera-plan I100_mixed_05_facilities_01=config/cameras/I100_mixed_05_facilities_01_camera_plan.json \
  --per-target 2 --negative-stride 5 \
  --out data/current_bent_mixed
```

Review the generated split audit against the frozen metadata before training. Different renderer or dependency versions can change image bytes and duplicate filtering. Keep the generated manifest with that training run instead of claiming it is the original dataset merely because the command is the same.

## Fine-tune from official checkpoints

Run in the Python vision environment. A CUDA device index can replace `cpu` when PyTorch is installed with compatible GPU support:

```bash
python -m extensions.vision_rgb_v1.train \
  --dataset data/current_bent_mixed \
  --out runs/train_seed106 \
  --epochs 5 --seed 106 --batch 8 --device cpu
```

The training entry point starts from the official `yolo26n.pt` and `yolo26n-cls.pt` checkpoints, not from a previous project model. It trains each model for five epochs, using detector input size 640 and classifier input size 224. The classification training view contains only train and validation folders so that automatic framework validation does not access the held-out test folder.

Seeds 106, 107 and 108 were examined in the project. The frozen assessment package uses the strict seed-106 weights. To repeat the seed comparison, use a new `--out` and the corresponding `--seed` for each run. Retraining can produce different bytes and results across hardware or software versions; record the generated provenance.

## Frozen inference policy

| Check | Setting |
|---|---:|
| Detection confidence | ≥ 0.35 |
| Classification confidence | ≥ 0.95 |
| Minimum box side | 12 px |
| Image-edge margin | 2 px |
| Candidate center radius | 0.35 of image scale, as implemented in the selector |
| Ambiguity gap | 0.08 |
| Crop expansion | 0.18 |
| Classifier input | 224 × 224 |

[`policy_seed106.json`](../config/vision/policy_seed106.json) is the authoritative machine-readable policy, including brightness checks. Keep it identical for fixed and mobile camera results. Thresholds must not be retuned on the test set or separately for the two observation methods.

For a single RGB image:

```bash
python -m extensions.vision_rgb_v1.pipeline \
  --image path/to/photo.png \
  --detector models/rgb_seed106/detector.pt \
  --classifier models/rgb_seed106/classifier.pt \
  --policy-json config/vision/policy_seed106.json \
  --out runs/image_assessment
```

This verifies the image-processing mechanism. The [reproduction guide](reproduction.md) adds the independent target-identity audit required for end-to-end inspection metrics.
