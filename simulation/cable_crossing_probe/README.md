# Cable crossing probe

This experiment runs the frozen Pollen walking policy against rigid capsule cables in a disposable MuJoCo container. It uses a fixed forward command, independently of Nav2.

Build the runtime using the installation instructions, then run:

```bash
bash scripts/cable_crossing_probe.sh --height-mm 5 --count 1
python3 simulation/cable_crossing_probe/batch.py bundle --height-mm 5
for height in 5 5.5 5.75 6 7 8 9 10; do
  python3 simulation/cable_crossing_probe/start_grid.py --height-mm "$height"
done
```

The height sweep uses 49 initial positions per height: x and y each take -30, -20, -15, 0, 15, 20, 30 mm. The bundle experiment has seven count/pitch configurations, each at three distinct starting states. These are deterministic sensitivity tests, not random independent replicates. Add `--gui` or `--record-gif` to an individual probe to inspect or render motion; recording increases wall time.

Cable top height equals its diameter, length is 1.10 m, and forward speed command is 0.40 m/s. Bundle center pitch is 1.5 or 3 times the cable diameter. Optional `--ceiling` places a rigid panel underside at 0.40 m. Geometry, policy, image hashes, contacts, poses and stopping rules are recorded in each local run directory.

Success requires the trunk to travel 0.35 m beyond the last cable edge, both feet 0.10 m beyond it, followed by 0.50 s stable motion. Foot contact is expected. Non-foot cable contact, ceiling contact, excessive tilt, falling, lateral escape or insufficient forward progress fails the trial. See constants in `probe.py` for exact thresholds. Separate straight-walk performance does not guarantee successful navigation and photography in the complete inspection pipeline.

The launcher defaults to `microduck-ufad:runtime`; `UFAD_PROBE_IMAGE` overrides it. It never modifies a running simulator or writes into the upstream installation on the host. Outputs stay under ignored `runs/cable_crossing_probe/`.
