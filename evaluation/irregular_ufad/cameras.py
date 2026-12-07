#!/usr/bin/env python3
"""PRE-95 truth-free, rotating fixed-camera placement for an irregular UFAD map.

This is a geometric preselection estimate. An actual RGB frame and human/model
assessment must establish whether the seal can be judged. Locations are chosen
once against *all* targets and reused for nested inspection lists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


DEFAULTS = {
    "width_px": 640, "height_px": 360, "fovy_deg": 45.0,
    "near_m": 0.02, "far_m": 15.0,
    "min_projected_width_px": 12.0,
    "max_incidence_deg": 75.0,
    "min_clear_sample_fraction": 0.6,
    "yaw_limits_rad": [-math.pi, math.pi],
    "pitch_limits_rad": [-0.6, 0.6],
}
SAMPLE_FRACTIONS = ((0.0, 0.0), (-0.65, -0.65), (-0.65, 0.65),
                    (0.65, -0.65), (0.65, 0.65))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _ray_box_distance(origin, direction, box):
    """First positive ray/AABB intersection distance, or infinity."""
    lo, hi = box["min"], box["max"]
    t0, t1 = 0.0, math.inf
    for i in range(3):
        d = direction[i]
        if abs(d) < 1e-12:
            if origin[i] < lo[i] or origin[i] > hi[i]:
                return math.inf
            continue
        a, b = (lo[i] - origin[i]) / d, (hi[i] - origin[i]) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return math.inf
    return t0 if t1 > 0 else math.inf


def _clear(origin, point, boxes):
    delta = [b - a for a, b in zip(origin, point)]
    distance = math.sqrt(_dot(delta, delta))
    if distance <= 1e-9:
        return False
    direction = [d / distance for d in delta]
    # Ignore a surface exactly at the target plane. Aperture geometry may
    # occupy that plane while still leaving the target visible.
    return all(_ray_box_distance(origin, direction, box) >= distance - 0.025
               for box in boxes)


def estimate_view(mount, target, occluders, config=DEFAULTS):
    """Return target-specific visibility estimate from a pan/tilt-at-one-spot camera."""
    camera = [float(mount[k]) for k in ("x", "y", "z")]
    center = [float(v) for v in target["host_position_map_m"]]
    normal_xy = target["host_normal_map_xy"]
    normal = [float(normal_xy[0]), float(normal_xy[1]), 0.0]
    normal_norm = math.sqrt(_dot(normal, normal))
    if normal_norm <= 0:
        raise ValueError(f"{target['id']}: zero host normal")
    normal = [v / normal_norm for v in normal]
    delta = [c - p for c, p in zip(camera, center)]
    distance = math.sqrt(_dot(delta, delta))
    if distance <= 1e-9:
        return {"eligible": False, "reason": "coincident"}
    front_cos = _dot(normal, delta) / distance
    if front_cos <= 0:
        return {"eligible": False, "reason": "back_face"}
    incidence_deg = math.degrees(math.acos(min(1.0, max(-1.0, front_cos))))
    if incidence_deg > config["max_incidence_deg"]:
        return {"eligible": False, "reason": "oblique", "incidence_deg": round(incidence_deg, 2)}
    if not config["near_m"] < distance < config["far_m"]:
        return {"eligible": False, "reason": "range", "distance_m": round(distance, 3)}
    opening = target.get("opening_dimensions_m", [0.1, 0.1])
    focal_y_px = config["height_px"] / (2 * math.tan(math.radians(config["fovy_deg"]) / 2))
    # Each target gets a centered exposure, so distance, obliqueness and
    # blockers matter; global FOV alone is not a coverage restriction.
    projected_width = float(opening[0]) * front_cos * focal_y_px / distance
    if projected_width < config["min_projected_width_px"]:
        return {"eligible": False, "reason": "resolution", "projected_width_px": round(projected_width, 2)}
    tangent = [-normal[1], normal[0], 0.0]
    clear = 0
    for sx, sy in SAMPLE_FRACTIONS:
        point = [center[i] + sx * float(opening[0]) / 2 * tangent[i]
                 + sy * float(opening[1]) / 2 * (1.0 if i == 2 else 0.0)
                 for i in range(3)]
        clear += _clear(camera, point, occluders)
    fraction = clear / len(SAMPLE_FRACTIONS)
    if fraction < config["min_clear_sample_fraction"]:
        return {"eligible": False, "reason": "occluded", "clear_sample_fraction": fraction}
    yaw = math.atan2(center[1] - camera[1], center[0] - camera[0])
    pitch = math.atan2(center[2] - camera[2], math.hypot(center[0] - camera[0], center[1] - camera[1]))
    yaw_limits = mount.get("yaw_limits_rad", config["yaw_limits_rad"])
    pitch_limits = mount.get("pitch_limits_rad", config["pitch_limits_rad"])
    if not (yaw_limits[0] <= yaw <= yaw_limits[1] and pitch_limits[0] <= pitch <= pitch_limits[1]):
        return {"eligible": False, "reason": "rotation_limit"}
    # A tie breaker for two candidates covering the same targets. Never uses
    # truth, model scores, or observed RGB.
    quality = fraction * min(2.0, projected_width / config["min_projected_width_px"]) * front_cos
    return {"eligible": True, "reason": "geometric_candidate",
            "distance_m": round(distance, 3),
            "incidence_deg": round(incidence_deg, 2),
            "projected_width_px": round(projected_width, 2),
            "clear_sample_fraction": fraction,
            "yaw_rad": round(yaw, 6), "pitch_rad": round(pitch, 6),
            "quality": round(quality, 6)}


def _inspection_sets(manifest, target_ids):
    raw = manifest.get("inspection_sets") or {str(len(target_ids)): target_ids}
    result = {}
    for label, value in raw.items():
        ids = value.get("target_ids") if isinstance(value, dict) else value
        if not isinstance(ids, list) or len(set(ids)) != len(ids) or not set(ids) <= set(target_ids):
            raise ValueError(f"invalid inspection set: {label}")
        result[str(label)] = ids
    if all(str(n) in result for n in (25, 50, 100)):
        if not set(result["25"]) <= set(result["50"]) <= set(result["100"]):
            raise ValueError("inspection sets must be nested: 25 ⊂ 50 ⊂ 100")
    return result


def build_plan(manifest: dict, manifest_sha256: str, config: dict | None = None) -> dict:
    config = dict(DEFAULTS | (config or {}))
    targets = manifest["targets"]
    ids = [target["id"] for target in targets]
    if not targets or len(set(ids)) != len(ids):
        raise ValueError("targets must have unique IDs")
    mounts = manifest["installable_camera_candidates"]
    if not mounts or len({m["id"] for m in mounts}) != len(mounts):
        raise ValueError("mount candidates must have unique IDs")
    boxes = manifest["geometry"]["occluder_boxes_map_m"]
    for box in boxes:
        if any(box["min"][k] >= box["max"][k] for k in range(3)):
            raise ValueError(f"invalid occluder box: {box['id']}")
    matrix = {}
    for mount in mounts:
        views = {}
        for target in targets:
            view = estimate_view(mount, target, boxes, config)
            if view["eligible"]:
                views[target["id"]] = view
        matrix[mount["id"]] = views
    # Greedy maximum coverage, with deterministic quality and ID ties. This
    # deliberately yields nested 1-, 2-, and 4-camera choices.
    selected = []
    seen = set()
    for _ in range(min(4, len(mounts))):
        choices = []
        for mount in mounts:
            mid = mount["id"]
            if mid in selected:
                continue
            new = set(matrix[mid]) - seen
            quality = sum(matrix[mid][tid]["quality"] for tid in new)
            choices.append((-len(new), -quality, mid))
        best = min(choices)[2]
        selected.append(best)
        seen.update(matrix[best])
    by_id = {m["id"]: m for m in mounts}
    sets = _inspection_sets(manifest, ids)
    arms = {}
    for budget in (1, 2, 4):
        if len(selected) < budget:
            continue
        chosen = selected[:budget]
        assignment = {}
        for tid in ids:
            options = [(matrix[mid][tid]["quality"], mid, matrix[mid][tid])
                       for mid in chosen if tid in matrix[mid]]
            if options:
                _, mid, view = max(options, key=lambda row: (row[0], row[1]))
                assignment[tid] = {"camera_id": mid, **view}
        coverage = {label: {"requested": len(subset),
                            "geometric_candidates": sum(tid in assignment for tid in subset),
                            "target_ids": [tid for tid in subset if tid in assignment]}
                    for label, subset in sets.items()}
        cameras = [{"id": mid,
                    "optical_center_map_m": [by_id[mid][k] for k in ("x", "y", "z")],
                    "orientation_mode": "rotating_in_place_per_target",
                    "mount_source": "installable_camera_candidates"}
                   for mid in chosen]
        arms[f"fixed_{budget}"] = {"camera_count": budget, "cameras": cameras,
                                   "coverage": coverage, "target_assignment": assignment}
    return {"schema_version": 1, "scene_id": manifest.get("scene_id"),
            "scene_manifest_sha256": manifest_sha256,
            "target_ids": ids, "inspection_sets": sets,
            "mount_candidates_count": len(mounts),
            "placement_method": "greedy_geometric_set_cover_v1",
            "placement_uses": ["target_positions", "target_normals", "opening_size",
                               "installable_mounts", "occluder_boxes"],
            "optics_and_eligibility": config,
            "selection_note": "Geometric preselection only; actual RGB visibility, human readability and model accuracy require separate evaluation.",
            "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        help="JSON overrides for geometric thresholds, calibrated on development scenes")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    raw = args.manifest.read_bytes()
    overrides = json.loads(args.config.read_text()) if args.config else None
    if overrides and set(overrides) - set(DEFAULTS):
        parser.error(f"unknown config keys: {sorted(set(overrides) - set(DEFAULTS))}")
    plan = build_plan(json.loads(raw), hashlib.sha256(raw).hexdigest(), overrides)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({"scene_id": plan["scene_id"], "camera_budgets": list(plan["arms"]),
                      "candidate_mounts": plan["mount_candidates_count"]}))


if __name__ == "__main__":
    main()
