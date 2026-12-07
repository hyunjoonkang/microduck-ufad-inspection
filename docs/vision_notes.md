# RGB assessment and evaluation interfaces

The public workflow uses the same full-frame image pipeline for fixed cameras A0/A1/A2/A4 and mobile robot B:

`RGB → YOLO26n assembly boxes → image-centered candidate selection → padded predicted crop → YOLO26n-cls sealed/missing or hold`.

No target coordinate, camera pose, robot qpos or state label enters `assess_rgb`. Acquisition still uses known target positions to aim the camera. Target IDs are attached outside inference. Recorded simulator state is used only afterward to verify which physical fitting the predicted box selected. Matching the state of a different fitting is **not** a correct inspection.

The final frozen seed-106 thresholds are detector confidence 0.35 and classifier confidence 0.95; the policy also handles small/edge-clipped boxes, ambiguous candidates and exposure. Hold is an operational outcome, not a third learned class. The classifier consumes a 224 × 224 square-padded predicted crop. Both networks start from official checkpoints and are separately fine-tuned.

## Required assets

- `models/rgb_seed106/detector.pt` and `classifier.pt` (ignored binary release assets).
- `config/vision/model_manifest.json`: hashes, original training versions and lineage.
- `config/vision/policy_seed106.json`: frozen operating policy.
- `config/vision/dataset_manifest.json`: metadata/annotations/splits only, no training image bytes.
- `config/vision/training_recipe.json`: current-scene generation settings.

The [v1.0.0 model bundle](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/download/v1.0.0/ufad-rgb-seed106-models.tar.gz) contains the fixed detector/classifier. Run `python scripts/download_models.py` to download and verify it. Models are Release assets rather than Git source files; do not substitute old ROI classifier weights.

## Replay, identity audit, and table

From the repository root, use the CPU vision container or an environment with the pinned dependencies. All output folders must be new.

```bash
python -m evaluation.rgb.replay \
  --result runs/final/bent_cable/B_N25/result.json \
  --image-root runs/final/bent_cable/B_N25/images \
  --detector models/rgb_seed106/detector.pt \
  --classifier models/rgb_seed106/classifier.pt \
  --policy-json config/vision/policy_seed106.json \
  --out runs/final/bent_cable/B_N25/rgb
```

`--image-root` deliberately relocates images when a saved result contains host paths but the container uses `/work`. Missing or modified captured PNGs fail validation; they are not silently reclassified as failed navigation. Legacy prediction fields in acquisition JSON are ignored.

Run the following in the simulator environment (MuJoCo plus robot assets). It reconstructs every captured frame from saved state and rejects a mean absolute pixel difference above 1 before generating segmentation references.

```bash
python -m evaluation.rgb.identity \
  --result runs/final/bent_cable/B_N25/result.json \
  --replay runs/final/bent_cable/B_N25/rgb/result.json \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --out runs/final/bent_cable/B_N25/identity.json
```

Reference identity is the largest connected visible plate component, matched to the selected predicted box with IoU ≥ 0.5. For B, the saved nearest qpos is used; for A, the recorded optical camera transform is used. This audit is separate from model inference. State truth enters only the next reporting step.

`config/evaluation/example_index.json` declares 21 acquisitions: 9 B missions plus 12 fixed-camera N100 sets. N25/N50 rows for A reuse images from the same N100 set, using the frozen nested target IDs. Run the report after all files named in the index exist:

```bash
python -m evaluation.rgb.report \
  --index config/evaluation/example_index.json --out runs/final/report
python -m evaluation.rgb.plot \
  --results runs/final/report/results.json --out runs/final/figures
```

The report refuses mixed weights/policies, stale audits, duplicate conditions and an incomplete 45-condition matrix. `--allow-incomplete` is an explicit smoke/development option and labels the output incomplete. It never fills absent rows with published numbers. The CSV/JSON preserve correct, held, wrong-target, unmatched-box, wrong-state and uncaptured counts; all target opportunities remain in the denominator. Travel, wall/simulation time and return status are retained separately for B. Timeout duration is measured attempt duration, including movement and recovery, rather than nominal waiting time.

Figures are generated from computed report rows: fixed/mobile comparisons; mobile acquisition and time; Bent cable/no-cable time with timeout contributions; RGB outcomes. PNG and PDF outputs remain ignored.

## Current-scene training

The historical folder suffix `current_bent_mixed_v2` describes the second current-scene dataset revision. It is unrelated to the discarded orange-seal UFAD scene v2. Only current Bent cable and Mixed cable are used in the frozen recipe. The metadata retains 837 RGB frames (628/115/94 train/validation/test), with 817 target-visible classification crops (610/113/94). Paired sealed/missing states share a physical 6 m zone split. Cross-partition visible targets and byte-identical RGB duplicates are excluded. Repeated synthetic textures remain correlated; this is not a real-site benchmark.

Inside the simulator environment:

```bash
MUJOCO_GL=egl python -m extensions.vision_rgb_v1.dataset \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --manifest config/variants/I100_mixed_05_facilities_01_manifest.json \
  --camera-plan I100_bent_04_facilities_01=config/cameras/I100_bent_04_facilities_01_camera_plan.json \
  --camera-plan I100_mixed_05_facilities_01=config/cameras/I100_mixed_05_facilities_01_camera_plan.json \
  --seed 106 --per-target 2 --negative-stride 5 --out data/current_bent_mixed
```

Inside the vision environment:

```bash
python -m extensions.vision_rgb_v1.train \
  --dataset data/current_bent_mixed --out models/training/seed106 \
  --epochs 5 --seed 106 --batch 8 --device 0
python -m extensions.vision_rgb_v1.evaluate \
  --dataset data/current_bent_mixed \
  --detector models/training/seed106/detector/weights/best.pt \
  --classifier models/training/seed106/classifier/weights/best.pt \
  --split test --policy-json config/vision/policy_seed106.json --out runs/training/seed106_test
```

Use `--device cpu` when needed. Seeds 107/108 are optional sensitivity repeats, not additional field samples. The training view exposes only train/validation directories and checks official starting-checkpoint SHA-256 values. Test images are withheld from the framework's automatic final evaluation. For a different model or dataset, use `--split val`, then `calibrate --validation ... --out ...`, freeze that policy, and only then run test. Do not tune the published policy on test or mission photos.

The dataset renderer and frozen trained weights are distinct reproducibility routes: rerender/retrain to reproduce the procedure; use the released fixed weights to reproduce the reported inference policy. GPU kernels, drivers, framework versions and renderer changes can change pixels, learned weights and trajectories. Existing mission photos overlap some training locations, so replay is a same-scene system check, not an independent field-accuracy estimate.

## Validation commands

```bash
python -m unittest extensions.vision_rgb_v1.test_extension -v
python -m unittest discover -s tests -p test_rgb_evaluation.py -v
```

Tests cover inference metadata isolation, missing-image failure, cross-split leakage, correct physical identity, full denominators, identical A/B policies, fixed subset handling and timeout accounting. Runtime validation details belong in the release verification record.
