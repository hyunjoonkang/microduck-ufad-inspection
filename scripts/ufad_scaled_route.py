#!/usr/bin/env python3
"""Bounded, deterministic route planning for scaled UFAD inspections.

This module has no ROS dependency, so a 25/50/75/100 point mission can be
validated before starting a simulator. Nav2 remains responsible for each leg.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path


def load_points(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
    else:
        import yaml
        data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("inspection manifest must be an object")
    points = data.get("points", data.get("targets"))
    if isinstance(points, list):
        points = {item["id"]: item for item in points}
    if not isinstance(points, dict) or not points:
        raise ValueError("inspection manifest requires a nonempty points mapping")
    for name, info in points.items():
        views = info.get("viewpoints")
        if views is not None:
            if not isinstance(views, list) or not views:
                raise ValueError(f"{name}: viewpoints must be nonempty")
            primary = min(views, key=lambda view: (view.get("priority", 999), view.get("id", "")))
            info["selected_viewpoint"] = primary
            info["body_goal"] = primary["body_goal"]
            info["head_pitch"] = primary.get("head_pitch_rad", primary.get("head_pitch", 0.0))
        goal = info.get("body_goal")
        target_xy = info.get("target_xy")
        if target_xy is None and info.get("host_position_map_m"):
            target_xy = info["host_position_map_m"][:2]
            info["target_xy"] = target_xy
        if not isinstance(goal, dict) or not all(k in goal for k in ("x", "y", "yaw")):
            raise ValueError(f"{name}: missing body_goal x/y/yaw")
        if not isinstance(target_xy, (list, tuple)) or len(target_xy) != 2:
            raise ValueError(f"{name}: missing target_xy")
        if not all(math.isfinite(float(value)) for value in
                   (goal["x"], goal["y"], goal["yaw"], *target_xy)):
            raise ValueError(f"{name}: coordinates must be finite")
    return data, points


def select_viewpoint_rank(points, rank):
    """Select the 1-based candidate rank without silently substituting a view."""
    if rank < 1:
        raise ValueError("viewpoint rank must be positive")
    for name, info in points.items():
        views = info.get("viewpoints")
        if not views:
            if rank != 1:
                raise ValueError(f"{name}: no alternate viewpoint rank {rank}")
            continue
        ordered = sorted(views, key=lambda view: (view.get("priority", 999), view.get("id", "")))
        if len(ordered) < rank:
            raise ValueError(f"{name}: no viewpoint rank {rank}")
        selected = ordered[rank - 1]
        info["selected_viewpoint"] = selected
        info["body_goal"] = selected["body_goal"]
        info["head_pitch"] = selected.get("head_pitch_rad", selected.get("head_pitch", 0.0))


def distributed_target_order(points):
    """Nested, spatially spread order: farthest-first within each zone, round robin."""
    zones = {}
    for name, info in points.items():
        zones.setdefault(info.get("zone", "default"), []).append(name)
    orders = {}
    for zone, names in sorted(zones.items()):
        remaining = set(names)
        locations = {name: points[name]["body_goal"] for name in names}
        cx = sum(float(p["x"]) for p in locations.values()) / len(locations)
        cy = sum(float(p["y"]) for p in locations.values()) / len(locations)
        first = max(remaining, key=lambda name: (
            math.hypot(float(locations[name]["x"]) - cx, float(locations[name]["y"]) - cy),
            name))
        selected = [first]
        remaining.remove(first)
        while remaining:
            next_name = max(remaining, key=lambda name: (
                min(math.hypot(float(locations[name]["x"]) - float(locations[chosen]["x"]),
                               float(locations[name]["y"]) - float(locations[chosen]["y"]))
                    for chosen in selected), name))
            selected.append(next_name)
            remaining.remove(next_name)
        orders[zone] = selected
    result = []
    for offset in range(max(map(len, orders.values()))):
        for zone in sorted(orders):
            if offset < len(orders[zone]):
                result.append(orders[zone][offset])
    return result


def select_targets(points, count=None, requested=None, distributed_count=None):
    if sum(bool(value) for value in (count, requested, distributed_count)) > 1:
        raise ValueError("choose --count, --distributed-count, or explicit target IDs")
    if requested:
        ids = list(requested)
    elif distributed_count is not None:
        if len(points) < distributed_count:
            raise ValueError(f"manifest contains {len(points)} targets; requested {distributed_count}")
        ids = distributed_target_order(points)[:distributed_count]
    elif count is not None:
        ids = sorted(points)
    else:
        ids = sorted(points)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("target list must be nonempty without duplicates")
    unknown = set(ids) - set(points)
    if unknown:
        raise ValueError(f"unknown target IDs: {sorted(unknown)}")
    if count is not None and len(ids) != count:
        raise ValueError(f"manifest contains {len(ids)} targets; requested {count}")
    return ids


def plan_route(points, ids, home, max_2opt_passes=3, zone_order=None):
    """Zone-contiguous nearest neighbour plus bounded 2-opt.

    Zone order follows the connected module chain supplied by the scene.
    Distance is a lower bound; Nav2 checks actual reachability per leg.
    Deterministic ID tie breaks make repeated plans reproducible.
    """
    if not ids or len(ids) != len(set(ids)) or set(ids) - set(points):
        raise ValueError("invalid target IDs")
    start = time.monotonic()
    poses = {name: points[name]["body_goal"] for name in ids}
    poses["home"] = home

    def distance(a, b):
        pa, pb = poses[a], poses[b]
        return math.hypot(float(pa["x"]) - float(pb["x"]),
                          float(pa["y"]) - float(pb["y"]))

    remaining = set(ids)
    order = []
    current = "home"
    zones = list(zone_order or sorted({points[name].get("zone", "default") for name in ids}))
    zones += sorted({points[name].get("zone", "default") for name in ids} - set(zones))
    for zone in zones:
        zone_remaining = {name for name in remaining if points[name].get("zone", "default") == zone}
        while zone_remaining:
            chosen = min(zone_remaining, key=lambda name: (distance(current, name), name))
            order.append(chosen)
            remaining.remove(chosen)
            zone_remaining.remove(chosen)
            current = chosen

    # A fixed pass cap prevents planning latency from growing unpredictably.
    passes = 0
    for _ in range(max_2opt_passes):
        changed = False
        for i in range(len(order) - 1):
            a = "home" if i == 0 else order[i - 1]
            b = order[i]
            for j in range(i + 1, len(order)):
                if points[order[j]].get("zone", "default") != points[b].get("zone", "default"):
                    break  # Preserve connected zone order.
                c = order[j]
                d = "home" if j == len(order) - 1 else order[j + 1]
                old = distance(a, b) + distance(c, d)
                new = distance(a, c) + distance(b, d)
                if new < old - 1e-9:
                    order[i:j + 1] = reversed(order[i:j + 1])
                    changed = True
                    break
            if changed:
                break
        passes += 1
        if not changed:
            break
    legs = [("home", order[0]), *zip(order, order[1:]), (order[-1], "home")]
    return {
        "planned_order": order,
        "planned_round_trip_euclidean_m": sum(distance(a, b) for a, b in legs),
        "plan_compute_s": time.monotonic() - start,
        "route_method": "connected_zone_nearest_neighbor_bounded_2opt",
        "two_opt_passes": passes,
        "zone_order": [zone for zone in zones if any(points[name].get("zone", "default") == zone for name in ids)],
        "cost_basis": "Euclidean lower bound; Nav2 resolves obstacles and zone portals per leg",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--count", type=int, choices=(25, 50, 75, 100))
    group.add_argument("--distributed-count", type=int, choices=(25, 50, 75, 100))
    group.add_argument("--targets", nargs="+")
    parser.add_argument("--home-x", type=float, default=0.0)
    parser.add_argument("--home-y", type=float, default=0.0)
    parser.add_argument("--home-yaw", type=float, default=0.0)
    args = parser.parse_args()
    data, points = load_points(args.config)
    ids = select_targets(points, args.count, args.targets, args.distributed_count)
    home = data.get("home", {"x": args.home_x, "y": args.home_y, "yaw": args.home_yaw})
    print(json.dumps({"scene_id": data.get("scene_id"), "requested_targets": ids,
                      "target_selection": "distributed_subset" if args.distributed_count else
                      ("full_scene" if args.count else "explicit_or_all"),
                      **plan_route(points, ids, home,
                                   zone_order=[zone["id"] for zone in data.get("zones", [])])}, indent=2))


if __name__ == "__main__":
    main()
