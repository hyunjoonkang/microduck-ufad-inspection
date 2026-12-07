#!/usr/bin/env python3
"""Set an initial 3D orbit that fits the selected scaled UFAD scene."""

import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    scene = json.loads(Path(args.manifest).read_text())
    bounds = [zone["design_bounds_m"] for zone in scene["zones"]]
    x0, y0 = min(box[0] for box in bounds), min(box[1] for box in bounds)
    x1, y1 = max(box[2] for box in bounds), max(box[3] for box in bounds)
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    distance = max(1.30 * (x1 - x0), 1.9 * (y1 - y0))
    config = Path(args.template).read_text()
    pattern = r"(?m)^(      Distance: ).*\n(      Focal Point:\n)(        X: ).*\n(        Y: ).*$"
    replacement = (f"\\g<1>{distance:.2f}\n\\g<2>\\g<3>{center_x:.2f}"
                   f"\n\\g<4>{center_y:.2f}")
    config, changed = re.subn(pattern, replacement, config, count=1)
    if changed != 1:
        raise ValueError("RViz Orbit view was not found in template")
    Path(args.out).write_text(config)
    print(f"RViz initial view: center=({center_x:.2f},{center_y:.2f}) m, distance={distance:.2f} m")


if __name__ == "__main__":
    main()
