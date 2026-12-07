#!/usr/bin/env python3
"""Isolated straight-walk cable crossing probe using Pollen v8 and BAM M6."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from threading import Event

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, "/opt/microduck_rl/scripts")
from infer_policy import (  # noqa: E402
    BAM_KP_FW, BAM_MODEL, BAM_MOTOR_NAME, BAM_VIN_MIN,
    PolicyInference, load_bam_model, load_mujoco_with_bam,
)

MODEL_DIR = Path("/opt/microduck_rl/src/mjlab_microduck/robot/microduck")
SOURCE_SCENE = MODEL_DIR / "scene.xml"
GENERATED_SCENE = MODEL_DIR / "scene_cable_crossing_probe.xml"
POLICY_PATH = Path("/opt/microduck-policies/velstand.onnx")
TIMESTEP = 0.005
CONTROL_STEPS = 4
SETTLE_S = 1.0
VX = 0.40
CABLE_CENTER_X = 0.55
CABLE_HALF_LENGTH_Y = 0.55
CEILING_UNDERSIDE_M = 0.40

# Frozen before the height sweep. A foot touching a cable is expected.
MAX_TILT_RAD = math.radians(50)
FALL_ROOT_Z_M = 0.075
FALL_HOLD_S = 0.10
STALL_WINDOW_S = 2.0
STALL_PROGRESS_M = 0.02
MAX_ABS_Y_M = 0.40
RECOVERY_S = 0.50
MAX_COMMAND_S = 12.0
FOOT_GEOMS = {"left_foot_collision", "right_foot_collision"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cable_positions(height_mm: float, count: int, pitch_ratio: float) -> list[float]:
    if height_mm <= 0 or count == 0:
        return []
    diameter = height_mm / 1000.0
    pitch = pitch_ratio * diameter
    return [CABLE_CENTER_X + (i - (count - 1) / 2.0) * pitch for i in range(count)]


def write_scene(args: argparse.Namespace) -> dict:
    """Run only in the disposable container; keep upstream and v1 untouched."""
    xml = SOURCE_SCENE.read_text()
    positions = cable_positions(args.height_mm, args.count, args.pitch_ratio)
    diameter = args.height_mm / 1000.0
    geom_lines = []
    for i, x in enumerate(positions, 1):
        r = diameter / 2
        geom_lines.append(
            f'<geom name="probe_cable_{i:02d}" type="capsule" '
            f'fromto="{x:.8f} {-CABLE_HALF_LENGTH_Y:.8f} {r:.8f} '
            f'{x:.8f} {CABLE_HALF_LENGTH_Y:.8f} {r:.8f}" '
            f'size="{r:.8f}" friction="1 0.005 0.0001" '
            'rgba="1 0.35 0.04 1" contype="1" conaffinity="1"/>'
        )
    if args.ceiling:
        geom_lines.append(
            '<geom name="probe_ceiling" type="box" pos="0.6 0 0.41" '
            'size="1.5 0.60 0.01" rgba="0.4 0.6 0.8 0.4" '
            'contype="1" conaffinity="1"/>'
        )
    if xml.count("</worldbody>") != 1:
        raise RuntimeError("Unexpected official scene structure")
    xml = xml.replace("</worldbody>", "\n".join(geom_lines) + "\n    </worldbody>")
    GENERATED_SCENE.write_text(xml)
    return {"positions_x_m": positions, "diameter_m": diameter,
            "cable_length_m": 2 * CABLE_HALF_LENGTH_Y,
            "friction": [1, 0.005, 0.0001],
            "ceiling_underside_m": CEILING_UNDERSIDE_M if args.ceiling else None}


def read_configuration(args: argparse.Namespace) -> dict:
    positions = cable_positions(args.height_mm, args.count, args.pitch_ratio)
    radius = args.height_mm / 2000.0
    last_edge = max(positions) + radius if positions else CABLE_CENTER_X
    return {
        "height_mm": args.height_mm, "count": len(positions),
        "pitch_ratio": args.pitch_ratio, "pitch_m": args.pitch_ratio * args.height_mm / 1000.0,
        "positions_x_m": positions, "cable_length_m": 2 * CABLE_HALF_LENGTH_Y,
        "last_cable_edge_x_m": last_edge, "finish_x_m": last_edge + 0.35,
        "ceiling_underside_m": CEILING_UNDERSIDE_M if args.ceiling else None,
        "initial_x_m": args.initial_x, "initial_y_m": args.initial_y,
        "command_vx_mps": VX, "settle_s": SETTLE_S, "max_command_s": MAX_COMMAND_S,
        "physics_timestep_s": TIMESTEP, "policy_timestep_s": TIMESTEP * CONTROL_STEPS,
        "thresholds": {"fall_root_z_m": FALL_ROOT_Z_M, "fall_hold_s": FALL_HOLD_S,
                       "max_tilt_deg": math.degrees(MAX_TILT_RAD),
                       "stall_window_s": STALL_WINDOW_S,
                       "stall_progress_m": STALL_PROGRESS_M,
                       "max_abs_y_m": MAX_ABS_Y_M, "recovery_s": RECOVERY_S},
    }


def make_policy(model: mujoco.MjModel, data: mujoco.MjData, bam):
    return PolicyInference(model, data, walking_onnx_path=str(POLICY_PATH),
                           action_scale=1.0, bam_ctrl=bam,
                           use_projected_gravity=True, new_cmd_obs=True)


def initialise(model, data, bam, args):
    mujoco.mj_resetData(model, data)
    policy = make_policy(model, data, bam)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    qa = int(model.jnt_qposadr[jid])
    data.qpos[qa:qa+7] = [args.initial_x, args.initial_y, .125, 1, 0, 0, 0]
    for i, idx in enumerate(policy.joint_qpos_indices):
        data.qpos[idx] = policy.default_pose[i]
    bam.reset(data.qpos)
    policy.set_position_targets(policy.default_pose)
    mujoco.mj_forward(model, data)
    return policy, qa


def contact_record(model, data, index, step, phase):
    c = data.contact[index]
    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or str(c.geom1)
    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or str(c.geom2)
    force = np.zeros(6)
    mujoco.mj_contactForce(model, data, index, force)
    if "probe_cable_" in g1 or "probe_cable_" in g2:
        surface = "cable"
    elif g1 == "probe_ceiling" or g2 == "probe_ceiling":
        surface = "ceiling"
    elif g1 == "floor" or g2 == "floor":
        surface = "floor"
    else:
        surface = "other"
    robot_geom = g2 if g1.startswith("probe_") or g1 == "floor" else g1
    return {
        "physics_step": step, "sim_s": float(data.time), "phase": phase,
        "surface": surface, "geom1": g1, "geom2": g2,
        "robot_geom": robot_geom, "is_foot": robot_geom in FOOT_GEOMS,
        "x": float(c.pos[0]), "y": float(c.pos[1]), "z": float(c.pos[2]),
        "penetration_m": max(0.0, -float(c.dist)),
        "normal_force_n": float(force[0]),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def trial(model, data, bam, args, viewer=None, controls=None):
    policy, qa = initialise(model, data, bam, args)
    cfg = read_configuration(args)
    foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)
                for n in ("left_foot", "right_foot")]
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    rows, contacts = [], []
    renderer = None
    frames = []
    if args.record_gif:
        renderer = mujoco.Renderer(model, height=144, width=256)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [CABLE_CENTER_X, 0, .11]
        cam.distance = 1.25
        cam.azimuth = 125
        cam.elevation = -27
    fall_steps = 0
    first_reach_s = None
    reason = None
    start_wall = time.monotonic()
    total_steps = int((SETTLE_S + MAX_COMMAND_S) / TIMESTEP)
    for step in range(total_steps):
        if viewer is not None and not viewer.is_running():
            reason = "viewer_closed"
            break
        if controls is not None and controls["reset"].is_set():
            controls["reset"].clear()
            reason = "manual_reset"
            break
        if controls is not None:
            pause_start = time.monotonic()
            while controls["pause"].is_set() and viewer.is_running():
                if controls["reset"].is_set() or controls["close"].is_set():
                    break
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                  mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "Cable probe PAUSED", "P resume | R reset | Q close"))
                viewer.sync()
                time.sleep(.05)
            start_wall += time.monotonic() - pause_start
            if controls["reset"].is_set():
                controls["reset"].clear()
                reason = "manual_reset"
                break
            if controls["close"].is_set():
                reason = "manual_close"
                break
        if step == int(SETTLE_S / TIMESTEP):
            policy.set_vel_cmd(VX, 0, 0)
        phase = "settle" if data.time < SETTLE_S else "command"
        if step % CONTROL_STEPS == 0:
            action = policy.infer()
            policy.apply_action(action)
        bam.update()
        mujoco.mj_step(model, data)
        quat = data.qpos[qa+3:qa+7]
        x, y, z = (float(v) for v in data.qpos[qa:qa+3])
        tilt = math.acos(np.clip(float(data.xmat[body_id, 8]), -1, 1))
        foot_x = [float(data.site_xpos[i, 0]) for i in foot_ids]
        foot_z = [float(data.site_xpos[i, 2]) for i in foot_ids]
        this_contacts = [contact_record(model, data, i, step, phase)
                         for i in range(data.ncon)]
        contacts.extend(this_contacts)
        cable_contacts = [c for c in this_contacts if c["surface"] == "cable"]
        ceiling_contacts = [c for c in this_contacts if c["surface"] == "ceiling"]
        nonfoot_cable = [c for c in cable_contacts if not c["is_foot"]]
        row = {
            "physics_step": step, "sim_s": float(data.time), "phase": phase,
            "command_vx_mps": VX if phase == "command" else 0,
            "x": x, "y": y, "z": z,
            "qw": float(quat[0]), "qx": float(quat[1]),
            "qy": float(quat[2]), "qz": float(quat[3]),
            "tilt_deg": math.degrees(tilt),
            "left_foot_x": foot_x[0], "left_foot_z": foot_z[0],
            "right_foot_x": foot_x[1], "right_foot_z": foot_z[1],
            "cable_foot_contacts": sum(c["is_foot"] for c in cable_contacts),
            "cable_nonfoot_contacts": len(nonfoot_cable),
            "ceiling_contacts": len(ceiling_contacts),
            "max_cable_normal_force_n": max((c["normal_force_n"] for c in cable_contacts), default=0),
        }
        rows.append(row)
        if renderer is not None and step % 100 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render().copy()))
        if phase == "command":
            fall_steps = fall_steps + 1 if (z < FALL_ROOT_Z_M or tilt > MAX_TILT_RAD) else 0
            if fall_steps * TIMESTEP >= FALL_HOLD_S:
                reason = "fall"
            elif ceiling_contacts:
                reason = "ceiling_collision"
            elif nonfoot_cable:
                reason = "nonfoot_cable_collision"
            elif abs(y) > MAX_ABS_Y_M:
                reason = "lateral_escape"
            elif data.time >= SETTLE_S + STALL_WINDOW_S:
                j = max(0, len(rows) - 1 - int(STALL_WINDOW_S / TIMESTEP))
                if rows[j]["phase"] == "command" and x - rows[j]["x"] < STALL_PROGRESS_M:
                    reason = "stall"
            if x >= cfg["finish_x_m"] and min(foot_x) >= cfg["last_cable_edge_x_m"] + .10:
                if first_reach_s is None:
                    first_reach_s = float(data.time)
            if first_reach_s is not None and data.time >= first_reach_s + RECOVERY_S:
                if reason is None:
                    reason = "passed"
        if viewer is not None and (step % 20 == 0 or reason):
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                              mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              f"Cable probe | {args.height_mm:g} mm x {args.count} | "
                              f"ceiling={args.ceiling}\n"
                              f"t={data.time:.1f}s x={x:.2f}/{cfg['finish_x_m']:.2f} m "
                              f"tilt={math.degrees(tilt):.1f} deg",
                              f"{reason or 'RUNNING'}\nP pause | R reset | Q close"))
            viewer.sync()
        if args.gui:
            target = start_wall + float(data.time)
            if target > time.monotonic():
                time.sleep(target - time.monotonic())
        if reason:
            break
    if reason is None:
        reason = "timeout"
    result = {
        "result": reason, "passed": reason == "passed", "config": cfg,
        "metrics": {
            "sim_duration_s": float(data.time), "command_duration_s": max(0, float(data.time) - SETTLE_S),
            "final_x_m": float(data.qpos[qa]), "final_y_m": float(data.qpos[qa+1]),
            "final_root_z_m": float(data.qpos[qa+2]),
            "max_tilt_deg": max((r["tilt_deg"] for r in rows), default=None),
            "min_root_z_m": min((r["z"] for r in rows), default=None),
            "max_abs_y_m": max((abs(r["y"]) for r in rows), default=None),
            "first_reach_s": first_reach_s,
            "contact_counts": dict(Counter(c["surface"] for c in contacts)),
            "cable_foot_contact_count": sum(c["surface"] == "cable" and c["is_foot"] for c in contacts),
            "cable_nonfoot_contact_count": sum(c["surface"] == "cable" and not c["is_foot"] for c in contacts),
            "ceiling_contact_count": sum(c["surface"] == "ceiling" for c in contacts),
            "max_cable_normal_force_n": max((c["normal_force_n"] for c in contacts if c["surface"] == "cable"), default=0),
        },
        "provenance": {
            "image": os.environ.get("PROBE_IMAGE", "unknown"),
            "image_id": os.environ.get("PROBE_IMAGE_ID", "unknown"),
            "source_scene_sha256": sha256(SOURCE_SCENE),
            "generated_scene_sha256": sha256(GENERATED_SCENE),
            "robot_model_sha256": sha256(MODEL_DIR / "robot_groundcontact.xml"),
            "policy_path": str(POLICY_PATH), "policy_sha256": sha256(POLICY_PATH),
            "policy_type": "official Pollen velstand v8 ONNX",
            "motor_model": f"BAM {BAM_MOTOR_NAME}/{BAM_MODEL}",
            "bam_kp_fw": BAM_KP_FW, "bam_vin_min": BAM_VIN_MIN,
            "bam_vin": 7.4, "bam_vin_drop_gain": .1,
            "mujoco_version": mujoco.__version__,
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GENERATED_SCENE, out / "scene.xml")
    if renderer is not None:
        renderer.close()
        if frames:
            frames[0].save(out / "motion.gif", save_all=True,
                           append_images=frames[1:], duration=500,
                           loop=0, optimize=True)
    write_csv(out / "physics_steps.csv", rows)
    write_csv(out / "contacts.csv", contacts)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"out": str(out), "result": reason, "metrics": result["metrics"]}, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("prepare", "run"))
    p.add_argument("--height-mm", type=float, default=0)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--pitch-ratio", type=float, default=1.5)
    p.add_argument("--ceiling", action="store_true")
    p.add_argument("--initial-x", type=float, default=0)
    p.add_argument("--initial-y", type=float, default=0)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--record-gif", action="store_true",
                   help="Save a 2 fps visual record of the same physics run")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.height_mm < 0 or args.count < 0 or args.pitch_ratio < 1:
        p.error("height and count must be non-negative; pitch ratio must be >= 1")
    if (args.height_mm == 0) != (args.count == 0):
        p.error("baseline requires height=0,count=0; cable tests require both >0")
    if args.mode == "prepare":
        print(json.dumps(write_scene(args)), flush=True)
        return
    bm = load_bam_model(BAM_KP_FW, 7.4, None)
    model, data, bam, _ = load_mujoco_with_bam(str(GENERATED_SCENE), bm, TIMESTEP, .1, BAM_VIN_MIN)
    if not args.gui:
        trial(model, data, bam, args)
        return
    import mujoco.viewer
    controls = {k: Event() for k in ("reset", "pause", "close")}
    def key_callback(key):
        if key == ord("R"):
            controls["reset"].set()
        elif key == ord("P"):
            if controls["pause"].is_set():
                controls["pause"].clear()
            else:
                controls["pause"].set()
        elif key == ord("Q"):
            controls["close"].set()
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.lookat[:] = [0.55, 0, .12]
        viewer.cam.distance = 1.35
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -27
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        viewer.sync()
        while viewer.is_running() and not controls["close"].is_set():
            result = trial(model, data, bam, args, viewer, controls)
            if result["result"] in ("viewer_closed", "manual_close"):
                # GLFW/GLX can crash while tearing down a passive viewer on X11.
                # The completed evidence is already flushed; terminate cleanly.
                os._exit(0)
            if result["result"] == "manual_reset":
                continue
            while viewer.is_running() and not controls["close"].is_set():
                if controls["reset"].is_set():
                    controls["reset"].clear()
                    break
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                  mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"FINAL: {result['result'].upper()}\n"
                                  f"{args.height_mm:g} mm x {args.count}, ceiling={args.ceiling}\n"
                                  f"x={result['metrics']['final_x_m']:.3f} m; "
                                  f"tilt_max={result['metrics']['max_tilt_deg']:.1f} deg",
                                  "P pause | R reset | Q close\nResult: result.json"))
                viewer.sync()
                time.sleep(.05)
        os._exit(0)


if __name__ == "__main__":
    main()
