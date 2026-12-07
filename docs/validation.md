# Release validation

This page records checks of the public release, not another experimental result set. Checks were performed on 7 December 2026 on the development Linux host. Generated evidence remains under ignored `runs/` and is not part of the source distribution.

| Check | Result | Boundary |
|---|---|---|
| Frozen scene inputs and nested N25/N50/N100 sets | Passed | Three final variants only |
| Bent cable/no-cable comparison | Passed | Identical maps and target definitions; exactly 18 cable geometries removed |
| Regenerate all three scenes | Passed, 15/15 files byte-identical | Scene XML, world XML, PGM, YAML and manifest per variant |
| Clean source checkout installation | Passed, 25 tests | Fresh Python 3.11 container; editable install with declared test dependencies |
| Detector/classifier checksums | Passed | Frozen strict seed-106 weights staged locally, not committed |
| Public B acquisition | 1/1 photo and return to start | P001 smoke, not an N25/N50/N100 benchmark; compatible original runtime image |
| Public fixed-camera acquisition | 25/25 Bent and 25/25 Mixed frames | Bent cable on the compatible original image; Mixed cable on the newly built image |
| Isolated 5 mm cable crossing | Passed | One center-start probe; does not replace the full height/start grid |
| Fresh runtime Docker build | Passed | Pinned public source revisions and original Pixi lockfile; new image also passed P001 capture and return |
| Fresh CPU vision Docker build | Passed | Standalone pinned PyTorch/Ultralytics recipe; actual RGB inference succeeded |
| RGB replay and offline identity audit | Passed | Fresh B and Bent A4 images; saved-state RGB reconstruction matched exactly |
| Full nine mobile missions / 45-condition table | Not rerun | Reproduction commands provided; no fabricated new totals |
| Full training and 392-trial cable sweep | Not rerun | Recipes and thresholds provided |

The first one-target B smoke took 33.742 s mission wall time and 28.7 s simulation time, with 1/1 image and successful return. This is an integration check, not a performance result. Image building and other validation activity can change host resource contention.

The newly built runtime repeated the B smoke successfully: 1/1 photo, successful return, 31.450 s mission wall time and 28.3 s simulation time. Its source/model configuration was identical; this check did not rerun the complete experimental matrix.

Unit and evaluation tests: **28 passed**, covering full denominators, target identity, rejection of unfinished/incomplete acquisition, source hashes, common A/B policy, dataset split boundaries and image-only inference, plus checksum and safe-extraction checks for the model downloader. Python sources and shell scripts also passed syntax checks.

The original development tree was compared with its pre-task baseline: **2,430 files, zero modified files**.

Historical first-run mission times included the previous online classifier's work. The public execution path intentionally separates RGB acquisition from detector/classifier replay. Rerunning it does not reproduce those historical wall times exactly; report acquisition time and analysis time separately. Numerical comparison of camera methods must use the same detector, classifier and frozen policy.

Publication: [v1.0.0](https://github.com/hyunjoonkang/microduck-ufad-inspection/releases/tag/v1.0.0) contains the separately licensed model and video assets. Source/model terms are AGPL-3.0-only; visual media terms are CC BY-NC-SA 4.0. The built runtime image is not redistributed. Original development files remain outside this repository.
