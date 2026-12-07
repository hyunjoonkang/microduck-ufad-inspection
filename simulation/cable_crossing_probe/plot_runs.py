#!/usr/bin/env python3
"""Make lightweight per-run position/contact plots from recorded physics steps."""

import csv
import html
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/cable_crossing_probe"


def points(rows, key, xmin, xmax, tmax):
    return " ".join(
        f"{80 + 640 * float(r['sim_s']) / tmax:.1f},"
        f"{335 - 240 * (float(r[key]) - xmin) / (xmax - xmin):.1f}"
        for r in rows[::20]
    )


def plot(run_dir: Path):
    result = json.loads((run_dir / "result.json").read_text())
    rows = list(csv.DictReader((run_dir / "physics_steps.csv").open()))
    cfg = result["config"]
    tmax = max(float(rows[-1]["sim_s"]), 1)
    xmin = min(-0.1, cfg["initial_x_m"] - .1)
    xmax = max(1.1, cfg["finish_x_m"] + .1)
    first = min(cfg["positions_x_m"]) - cfg["height_mm"] / 2000 if cfg["positions_x_m"] else None
    last = max(cfg["positions_x_m"]) + cfg["height_mm"] / 2000 if cfg["positions_x_m"] else None
    def y(v): return 335 - 240 * (v - xmin) / (xmax - xmin)
    title = f"{cfg['height_mm']:g} mm, {cfg['count']} cable(s), pitch {cfg['pitch_ratio']:g}d"
    status = result["result"].upper()
    color = "#0b8f55" if result["passed"] else "#c84d44"
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420" viewBox="0 0 800 420">',
        '<rect width="800" height="420" fill="#f8fafc"/>',
        f'<text x="26" y="38" font-family="sans-serif" font-size="19" fill="#172b3c">{html.escape(title)}</text>',
        f'<text x="610" y="38" font-family="sans-serif" font-size="19" fill="{color}">{status}</text>',
        '<line x1="80" y1="95" x2="80" y2="335" stroke="#718397"/>',
        '<line x1="80" y1="335" x2="720" y2="335" stroke="#718397"/>',
    ]
    if first is not None:
        s += [f'<rect x="80" y="{y(last):.1f}" width="640" height="{y(first)-y(last):.1f}" fill="#ffb36a" opacity="0.28"/>',
              f'<text x="84" y="{y(first)-7:.1f}" font-family="sans-serif" font-size="12">cable zone</text>']
    s += [f'<line x1="80" y1="{y(cfg["finish_x_m"]):.1f}" x2="720" y2="{y(cfg["finish_x_m"]):.1f}" stroke="#0b8f55" stroke-dasharray="6 4"/>',
          f'<polyline points="{points(rows,"x",xmin,xmax,tmax)}" fill="none" stroke="#1560a6" stroke-width="3"/>',
          f'<polyline points="{points(rows,"left_foot_x",xmin,xmax,tmax)}" fill="none" stroke="#78869a" stroke-width="1.5"/>',
          f'<polyline points="{points(rows,"right_foot_x",xmin,xmax,tmax)}" fill="none" stroke="#b67d92" stroke-width="1.5"/>',
          '<text x="80" y="370" font-family="sans-serif" font-size="12">Simulation time →</text>',
          '<text x="100" y="400" font-family="sans-serif" font-size="12" fill="#1560a6">Blue: body X</text>',
          '<text x="250" y="400" font-family="sans-serif" font-size="12" fill="#78869a">Gray/pink: feet X</text>',
          '<text x="470" y="400" font-family="sans-serif" font-size="12" fill="#0b8f55">Dashed: finish line</text>',
          '</svg>']
    (run_dir / "trajectory.svg").write_text("\n".join(s) + "\n")
    animate(rows, result, run_dir / "trace.gif")


def animate(rows, result, output):
    """2D motion evidence made from the recorded physics-step states."""
    cfg = result["config"]
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 14)
    small = ImageFont.truetype(font_path, 12)
    xmax = max(1.1, cfg["finish_x_m"] + .10)
    x_to_px = lambda x: 55 + int(520 * (x + .10) / (xmax + .10))
    n_frames = min(24, max(2, len(rows) // 100))
    frame_indices = sorted(set(int(i * (len(rows) - 1) / (n_frames - 1))
                               for i in range(n_frames)))
    frames = []
    for idx in frame_indices:
        r = rows[idx]
        im = Image.new("RGB", (640, 300), "#f7f9fc")
        d = ImageDraw.Draw(im)
        d.text((25, 15), f"{cfg['height_mm']:g} mm x {cfg['count']} cables | "
                f"{float(r['sim_s']):.2f} s", font=font, fill="#172b3c")
        d.text((25, 39), f"body x={float(r['x']):.3f} m, y={float(r['y']):+.3f} m, "
                f"tilt={float(r['tilt_deg']):.1f} deg", font=small, fill="#526879")
        d.line((55, 190, 585, 190), fill="#40576b", width=3)
        for i, cx in enumerate(cfg["positions_x_m"], 1):
            px = x_to_px(cx)
            d.rectangle((px - 3, 115, px + 3, 228), fill="#df8b32")
            d.text((px - 8, 235), str(i), font=small, fill="#b76512")
        fx = x_to_px(cfg["finish_x_m"])
        d.line((fx, 100, fx, 225), fill="#20a46a", width=2)
        d.text((fx - 20, 82), "finish", font=small, fill="#167c4e")
        bx = x_to_px(float(r["x"]))
        lx = x_to_px(float(r["left_foot_x"]))
        rx = x_to_px(float(r["right_foot_x"]))
        d.ellipse((bx - 11, 118, bx + 11, 140), fill="#1e64a0")
        d.ellipse((lx - 5, 181, lx + 5, 191), fill="#7b8599")
        d.ellipse((rx - 5, 195, rx + 5, 205), fill="#ba7384")
        d.text((25, 268), "Blue body | gray/pink feet | orange fixed cables", font=small, fill="#40576b")
        d.text((455, 268), "foot contact: " + r["cable_foot_contacts"],
               font=small, fill="#b76512")
        if idx == frame_indices[-1]:
            color = "#0b8f55" if result["passed"] else "#c84d44"
            d.text((440, 15), result["result"].upper(), font=font, fill=color)
        frames.append(im)
    frames[0].save(output, save_all=True, append_images=frames[1:],
                   duration=250, loop=0, optimize=True)


def main():
    n = 0
    for result_file in RUNS.rglob("result.json"):
        run_dir = result_file.parent
        if (run_dir / "physics_steps.csv").exists():
            plot(run_dir)
            n += 1
    print(f"Created {n} trajectory plots")


if __name__ == "__main__":
    main()
