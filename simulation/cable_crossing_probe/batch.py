#!/usr/bin/env python3
"""Run the UFAD matrix serially without touching UFAD/Nav2 processes."""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/cable_crossing_probe.sh"
OUTPUT = ROOT / "runs/cable_crossing_probe"
STARTS = (
    ("left", -0.015, +0.015),
    ("center", 0.0, 0.0),
    ("right", +0.015, -0.015),
)


def parse_cases(raw):
    cases = []
    for item in raw.split(","):
        height, count, pitch = item.split(":")
        cases.append((float(height), int(count), float(pitch), True))
    return cases


def cases_for(args):
    if args.stage == "initial":
        return [(0, 0, 1.5, False)] + [(h, 1, 1.5, False) for h in (5, 10, 15, 20)]
    if args.stage == "bundle":
        if args.height_mm is None:
            raise SystemExit("--height-mm required for bundle stage")
        return [(args.height_mm, n, p, False)
                for n in (1, 2, 3, 5)
                for p in ((1.5,) if n == 1 else (1.5, 3.0))]
    if not args.cases:
        raise SystemExit("--cases h:n:p,h:n:p required for ceiling stage")
    return parse_cases(args.cases)


def label(h, n, p, ceiling):
    return f"{'ceiling_' if ceiling else ''}h{h:g}_n{n}_p{p:g}".replace(".", "p")


def render_svg(rows, path):
    case_names = list(dict.fromkeys(r["case"] for r in rows))
    width, row_h = 850, 34
    height = 85 + row_h * len(case_names)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        '<text x="20" y="32" font-family="sans-serif" font-size="20" fill="#172b3c">UFAD cable crossing matrix</text>',
        '<text x="370" y="59" font-family="sans-serif" font-size="13">left / center / right start</text>',
    ]
    by_case = {c: [r for r in rows if r["case"] == c] for c in case_names}
    for i, case in enumerate(case_names):
        y = 76 + row_h * i
        parts.append(f'<text x="20" y="{y+20}" font-family="sans-serif" font-size="13">{case}</text>')
        for j, r in enumerate(by_case[case]):
            x = 350 + j * 150
            color = "#31a66b" if r["passed"] else "#d9675b"
            parts.append(f'<rect x="{x}" y="{y}" width="135" height="27" rx="5" fill="{color}"/>')
            parts.append(f'<text x="{x+8}" y="{y+19}" font-family="sans-serif" font-size="12" fill="white">{r["start"]}: {r["result"]}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n")


def render_png(rows, path):
    case_names = list(dict.fromkeys(r["case"] for r in rows))
    im = Image.new("RGB", (900, 94 + 42 * len(case_names)), "#f7f9fc")
    d = ImageDraw.Draw(im)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title = ImageFont.truetype(font_path, 21)
    body = ImageFont.truetype(font_path, 14)
    small = ImageFont.truetype(font_path, 12)
    d.text((20, 15), "UFAD cable crossing", font=title, fill="#172b3c")
    d.text((390, 55), "left / center / right initial states", font=body, fill="#526879")
    for i, case in enumerate(case_names):
        y = 88 + 42 * i
        d.text((20, y + 8), case, font=body, fill="#172b3c")
        for j, r in enumerate([r for r in rows if r["case"] == case]):
            x = 380 + j * 164
            color = "#31a66b" if r["passed"] else "#d9675b"
            d.rounded_rectangle((x, y, x + 150, y + 32), radius=5, fill=color)
            d.text((x + 8, y + 8), f"{r['start']}: {r['result']}", font=small, fill="white")
    im.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("initial", "bundle", "ceiling"))
    p.add_argument("--height-mm", type=float)
    p.add_argument("--cases", help="ceiling cases as height_mm:count:pitch_ratio,...")
    p.add_argument("--record-gif", action="store_true",
                   help="Save a slow software-rendered 3D GIF for every trial")
    p.add_argument("--batch-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = p.parse_args()
    batch_dir = OUTPUT / f"{args.batch_id}_{args.stage}"
    batch_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for height, count, pitch, ceiling in cases_for(args):
        case = label(height, count, pitch, ceiling)
        for name, x, y in STARTS:
            run_id = f"{batch_dir.name}/{case}_{name}"
            run_dir = OUTPUT / run_id
            cmd = ["bash", str(LAUNCHER), "--height-mm", str(height),
                   "--count", str(count), "--pitch-ratio", str(pitch),
                   "--initial-x", str(x), "--initial-y", str(y)]
            if args.record_gif:
                cmd += ["--record-gif"]
            if ceiling:
                cmd += ["--ceiling"]
            env = os.environ.copy()
            env["PROBE_RUN_ID"] = run_id
            cp = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "launcher.log").write_text(cp.stdout)
            result_path = run_dir / "result.json"
            if not result_path.exists():
                raise RuntimeError(f"Probe failed: {run_dir} (exit {cp.returncode})\n{cp.stdout[-2000:]}")
            result = json.loads(result_path.read_text())
            m = result["metrics"]
            row = {"case": case, "start": name, "initial_x_m": x, "initial_y_m": y,
                   "height_mm": height, "count": count, "pitch_ratio": pitch,
                   "ceiling": ceiling, "result": result["result"], "passed": result["passed"],
                   "final_x_m": m["final_x_m"], "final_y_m": m["final_y_m"],
                   "max_tilt_deg": m["max_tilt_deg"],
                   "cable_foot_contact_count": m["cable_foot_contact_count"],
                   "cable_nonfoot_contact_count": m["cable_nonfoot_contact_count"],
                   "ceiling_contact_count": m["ceiling_contact_count"],
                   "max_cable_normal_force_n": m["max_cable_normal_force_n"],
                   "run_dir": str(run_dir.relative_to(ROOT))}
            rows.append(row)
            print(f"{case:28} {name:7} {result['result']:24} "
                  f"x={m['final_x_m']:.3f} y={m['final_y_m']:+.3f} "
                  f"foot_contact={m['cable_foot_contact_count']}", flush=True)
            (batch_dir / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (batch_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    render_svg(rows, batch_dir / "heatmap.svg")
    render_png(rows, batch_dir / "heatmap.png")
    print(f"Summary: {batch_dir}", flush=True)


if __name__ == "__main__":
    main()
