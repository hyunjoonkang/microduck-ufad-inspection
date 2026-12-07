#!/usr/bin/env python3
"""Map cable-crossing sensitivity to independent x/y start positions."""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from plot_runs import plot


ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts/cable_crossing_probe.sh"
OUTPUT = ROOT / "runs/cable_crossing_probe"
STARTS_M = (-0.030, -0.020, -0.015, 0.0, 0.015, 0.020, 0.030)


def render_grid(rows, output, height_mm=10.0):
    font_file = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_file, 17)
    small = ImageFont.truetype(font_file, 14)
    cell = 72
    left, top = 112, 85
    im = Image.new("RGB", (left + cell * len(STARTS_M) + 20,
                          top + cell * len(STARTS_M) + 55), "#f7f9fc")
    draw = ImageDraw.Draw(im)
    draw.text((15, 12), f"{height_mm:g} mm cable: start position grid", font=font, fill="#172b3c")
    draw.text((left + 5, 46), "initial y (m)", font=small, fill="#526879")
    lookup = {(r["initial_x_m"], r["initial_y_m"]): r for r in rows}
    for col, y in enumerate(STARTS_M):
        draw.text((left + col * cell + 8, 67), f"{y:+.3f}", font=small, fill="#172b3c")
    for row, x in enumerate(STARTS_M):
        draw.text((14, top + row * cell + 22), f"{x:+.3f}", font=small, fill="#172b3c")
        for col, y in enumerate(STARTS_M):
            result = lookup[(x, y)]
            color = {"passed": "#31a66b", "stall": "#d9675b"}.get(
                result["result"], "#d79632")
            px, py = left + col * cell, top + row * cell
            draw.rounded_rectangle((px + 2, py + 2, px + cell - 5, py + cell - 5),
                                   radius=7, fill=color)
            draw.text((px + 10, py + 14), result["result"].upper().replace("LATERAL_", "")[:7],
                      font=small, fill="white")
            draw.text((px + 10, py + 36), f"x={result['final_x_m']:.2f}",
                      font=small, fill="white")
    draw.text((14, top + cell * len(STARTS_M) + 12),
              "Rows: initial x (m)   |   Columns: initial y (m)   |   green=pass, red=stall, amber=other",
              font=small, fill="#526879")
    im.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--height-mm", type=float, default=10.0)
    args = parser.parse_args()
    if args.height_mm <= 0:
        parser.error("--height-mm must be positive")
    height_label = f"{args.height_mm:g}".replace(".", "p")
    batch = OUTPUT / f"{args.batch_id}_h{height_label}_start_grid"
    batch.mkdir(parents=True, exist_ok=False)
    rows = []
    for x in STARTS_M:
        for y in STARTS_M:
            name = f"x{x:+.3f}_y{y:+.3f}".replace("+", "p").replace("-", "m").replace(".", "p")
            run_id = f"{batch.name}/{name}"
            run_dir = OUTPUT / run_id
            env = os.environ.copy()
            env["PROBE_RUN_ID"] = run_id
            command = ["bash", str(PROBE), "--height-mm", str(args.height_mm), "--count", "1",
                       "--initial-x", str(x), "--initial-y", str(y)]
            done = subprocess.run(command, cwd=ROOT, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "launcher.log").write_text(done.stdout)
            result_file = run_dir / "result.json"
            if done.returncode or not result_file.exists():
                raise RuntimeError(f"{name}: launcher failed (exit {done.returncode}); see {run_dir / 'launcher.log'}")
            result = json.loads(result_file.read_text())
            metrics = result["metrics"]
            row = {"height_mm": args.height_mm, "initial_x_m": x, "initial_y_m": y,
                   "result": result["result"], "passed": result["passed"],
                   "final_x_m": metrics["final_x_m"], "final_y_m": metrics["final_y_m"],
                   "sim_duration_s": metrics["sim_duration_s"],
                   "cable_foot_contact_count": metrics["cable_foot_contact_count"],
                   "cable_nonfoot_contact_count": metrics["cable_nonfoot_contact_count"],
                   "max_cable_normal_force_n": metrics["max_cable_normal_force_n"],
                   "run_dir": str(run_dir.relative_to(ROOT))}
            rows.append(row)
            print(f"{name}: {row['result']} (final x={row['final_x_m']:.3f} m)", flush=True)
    for row in rows:
        plot(ROOT / row["run_dir"])
    with (batch / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render_grid(rows, batch / "start_grid.png", args.height_mm)
    (batch / "summary.json").write_text(json.dumps({
        "height_mm": args.height_mm, "count": 1, "x_values_m": STARTS_M, "y_values_m": STARTS_M,
        "total": len(rows), "passed": sum(r["passed"] for r in rows),
        "stalled": sum(r["result"] == "stall" for r in rows),
        "other": {result: sum(r["result"] == result for r in rows)
                  for result in sorted(set(r["result"] for r in rows) - {"passed", "stall"})},
        "note": "Deterministic different start states, not a random success-probability sample.",
    }, indent=2) + "\n")
    print(f"Summary: {batch}", flush=True)


if __name__ == "__main__":
    main()
