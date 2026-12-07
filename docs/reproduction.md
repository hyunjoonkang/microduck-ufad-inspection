# Reproduce the final experiment procedure

The release covers the final presentation's **first-run design**: Bent without cables, Bent with cables, and Mixed with cables; 25, 50 and 100 inspection targets; A0/A1/A2/A4 fixed observation and mobile robot B. A fixed N100 capture set supplies its nested N25/N50 subsets. It is not duplicated into independent repeated samples.

Complete [installation](installation.md) first. Always use a fresh output path. The examples below assume the repository root and keep generated data under ignored directories.

## Run the declared workflow

Preview all acquisition, RGB assessment, identity-audit and reporting commands without executing them:

```bash
python scripts/reproduce.py
```

After reviewing the plan and installing the model assets, execute each stage sequentially:

```bash
python scripts/reproduce.py --stage acquire --execute
python scripts/reproduce.py --stage analyze --execute
python scripts/reproduce.py --stage report --execute
```

The default index uses `runs/final/`. Existing output directories are not overwritten. To first run a single condition, use `--stage acquire --scene bent_no_cable --method B --count 25 --execute`; use the same filters with `--stage analyze` for its RGB assessment and identity audit. Fixed cameras acquire N100 once; the report derives N25/N50 from that capture set.

The final report requires all 45 conditions. The explicit commands below explain the procedure and show how to use independent output directories for another batch.

## 1. Acquire the nine mobile missions

Run serially to avoid sharing simulation resources or affecting wall-time measurements:

```bash
batch_stamp=$(date +%Y%m%dT%H%M%S)

for scene in bent_no_cable bent_cable mixed_cable; do
  case "$scene" in
    bent_no_cable) scene_id=I100_bent_04_facilities_no_cable_01 ;;
    bent_cable) scene_id=I100_bent_04_facilities_01 ;;
    mixed_cable) scene_id=I100_mixed_05_facilities_01 ;;
  esac

  for n in 25 50 100; do
    bash scripts/ufad_final_run.sh \
      --manifest "config/variants/${scene_id}_manifest.json" \
      --count "$n" --method B \
      --out "runs/${batch_stamp}/${scene}_N${n}_B"
  done
done
```

The runner stores raw photos, per-target attempts, elapsed simulation/wall time, trajectory and return status. A completed process does not mean every target was photographed. Inspect `mission_outcome`, captured targets and `return_home` in `result.json`.

The default navigation timeout is **180 wall-clock seconds per target**; return timeout is also 180 seconds. Record any override. Failed-attempt time includes movement, obstruction and recovery, rather than only time spent stationary.

The public acquisition runner removes the historical coordinate-ROI inference worker. The final presentation assessed saved photos with the RGB detector/classifier, while its original mission wall times still included those earlier inline assessment calls. Public reruns therefore reproduce the acquisition behavior and final RGB evaluation procedure, but their mission wall times are not a byte-for-byte or timing-exact replay of the historical runs. Report acquisition time and offline analysis time separately.

## 2. Acquire the twelve fixed-camera sets

Use the frozen camera plan corresponding to each scene and capture N100 once per arm:

```bash
for scene_id in \
  I100_bent_04_facilities_no_cable_01 \
  I100_bent_04_facilities_01 \
  I100_mixed_05_facilities_01; do
  for arm in A0 A1 A2 A4; do
    bash scripts/ufad_final_camera.sh \
      --manifest "config/variants/${scene_id}_manifest.json" \
      --camera-plan "config/cameras/${scene_id}_camera_plan.json" \
      --arm "$arm" --count 100 \
      --out "runs/${batch_stamp}/${scene_id}_${arm}"
  done
done
```

A0 uses the entrance position. A1/A2/A4 use nested sets of one, two and four fixed installation positions, with one assigned view per target. The renderer captures images only; RGB analysis is the next step for **both A and B**.

## 3. Apply the same RGB assessment to every acquisition

For each acquisition `result.json`:

```bash
bash scripts/vision.sh evaluation.rgb.replay \
  --result runs/ACQUISITION/result.json \
  --detector models/rgb_seed106/detector.pt \
  --classifier models/rgb_seed106/classifier.pt \
  --policy-json config/vision/policy_seed106.json \
  --image-root runs/ACQUISITION/images \
  --out runs/ACQUISITION/rgb
```

Replace `ACQUISITION` with the actual run directory. The replay uses full RGB images, detects bounding boxes, selects/crops a candidate and predicts a state or withholds a decision. It preserves uncaptured targets as uncaptured; it does not infer their state from a label file. If moving an acquisition folder, `--image-root` can locate the saved PNGs.

## 4. Audit the selected target independently

A correct state prediction on a different visible penetration must not be counted as a correct inspection. The identity audit reconstructs the scene at the saved camera state and compares the selected box with target segmentation. The audit uses ground truth only after inference.

Run it in the simulation environment, replacing the acquisition and manifest paths:

```bash
bash scripts/audit_rgb.sh \
  --result runs/ACQUISITION/result.json \
  --replay runs/ACQUISITION/rgb/result.json \
  --manifest config/variants/I100_bent_04_facilities_01_manifest.json \
  --out runs/ACQUISITION/identity.json
```

The audit produces target-identity evidence; it does not replace the predicted crop with a ground-truth crop. The acquisition manifest must match the scene actually photographed.

## 5. Build the comparison report

Create an experiment index from `config/evaluation/example_index.json`. Each entry identifies the acquisition result, RGB replay, identity audit, scene manifest and truth file. Include nine B acquisitions and twelve fixed N100 acquisitions for the complete table.

```bash
python -m evaluation.rgb.report \
  --index runs/experiment_index.json \
  --out runs/final_report
```

The report verifies consistent models and policy across A/B and checks input hashes. A complete index yields 45 condition rows. For an explicitly partial validation only, use `--allow-incomplete`; missing conditions must remain visible rather than being treated as zero-result experiments.

| Metric | Denominator or interpretation |
|---|---|
| Capture fraction | Captured images / all N inspection targets |
| Correct inspection fraction | Correct intended target **and** correct state / all N targets |
| Missing cases recovered | Correctly identified and classified missing targets / true missing targets |
| Held decisions | Captured targets where the decision policy withheld a result |
| Missed acquisition | Targets without a captured image; distinct from the `missing` material class |
| Mission time and distance | Recorded wall time, simulation time and traveled distance; different measures |
| Return to start | A separate success/failure outcome |
| Timeout cost | Elapsed failed-attempt time, including movement and recovery |

Keep all N targets in the denominator, including navigation failure, no image and withheld decision. Aggregate totals across N25/N50/N100 count repeated inspection instances; they are not a count of unique physical penetrations. Repeated runs should be indexed and reported by repetition rather than silently pooled into a single first-run table.

## 6. Reproduce isolated cable tests

See the [cable-crossing probe](../simulation/cable_crossing_probe/README.md) for commands and exact success criteria. Its fixed straight-walking command tests a different task from Nav2-guided navigation and photography.

- Height/start-position sweep: eight cable heights × 49 initial positions = 392 trials.
- Consecutive cables: seven cable-count/spacing conditions × three starting states = 21 trials.

Keep these results separate from the nine mobile inspection missions. Their purpose is to compare a controlled crossing task with the behavior observed in the complete inspection pipeline.

## Regenerate scene assets without changing the frozen inputs

```bash
python scripts/regenerate_scenes.py --out runs/regenerated_scenes_check
```

This writes the three scene variants into an isolated output directory and compares regenerated assets with the bundled world, map and manifest files. Use the bundled frozen inputs for the direct reproduction commands above; replacing them can invalidate camera-plan provenance hashes.

## Evidence to retain locally

Retain the source commit, scene/model/policy hashes, runtime image digest, hardware description, acquisition records, photos, RGB predictions, identity audits and report index. Generated outputs are ignored by Git. A report generated from a new run is a new reproduction result; it should not be relabeled as the historical first-run dataset.
