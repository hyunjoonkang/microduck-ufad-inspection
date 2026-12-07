#!/usr/bin/env python3
"""Derive a cable-free Bent facilities scene without changing the source scene.

The scene is a development variant of the frozen I100 Bent facilities scene.
It retains the same map and inspection sets; only cable geoms are removed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, label

ROOT = Path(__file__).resolve().parents[3]
SOURCE_ID = "I100_bent_04_facilities_01"
NEW_ID = "I100_bent_04_facilities_no_cable_01"
SOURCE_MANIFEST = ROOT / "config/variants" / f"{SOURCE_ID}_manifest.json"
NEW_MANIFEST = ROOT / "config/variants" / f"{NEW_ID}_manifest.json"
NEW_TRUTH = ROOT / "config/variants" / f"{NEW_ID}_truth.json"
DEST = ROOT / "simulation/variants/bent_facilities_no_cable_01/generated/realistic"
FLOORPLAN = DEST.parent / "floorplan.png"
REPORT = ROOT / "runs/bent_facilities_no_cable_01_verification/derivation_checks.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def cable_geom(name: str) -> bool:
    return name.startswith("facility_") and ("_floor_cable_" in name or "_tray_cable_" in name)


def geom_attributes(path: Path) -> dict[str, dict[str, str]]:
    root = ET.parse(path).getroot()
    return {geom.attrib["name"]: geom.attrib for geom in root.iter("geom") if "name" in geom.attrib}


def normalized_xml(element: ET.Element) -> tuple:
    return (element.tag, tuple(sorted(element.attrib.items())), (element.text or "").strip(),
            tuple(normalized_xml(child) for child in element))


def draw_floorplan(manifest: dict) -> None:
    map_path = ROOT / manifest["assets"]["map_pgm"]
    pixels = np.asarray(Image.open(map_path))
    image = Image.fromarray(np.where(pixels == 0, 40, 245).astype("uint8")).convert("RGB")
    paint = ImageDraw.Draw(image)
    frame = manifest["coordinate_frames"]
    resolution = frame["map_resolution_m"]
    ox, oy = frame["map_origin_m"]
    for target in manifest["targets"]:
        x, y = target["target_xy"]
        px = (x - ox) / resolution
        py = image.height - (y - oy) / resolution
        paint.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#df7a35")
    FLOORPLAN.parent.mkdir(parents=True, exist_ok=True)
    image.save(FLOORPLAN)


def connected_viewpoints(manifest: dict) -> tuple[bool, int, list[str]]:
    pixels = np.asarray(Image.open(ROOT / manifest["assets"]["map_pgm"]))[::-1]
    frame = manifest["coordinate_frames"]
    resolution = frame["map_resolution_m"]
    ox, oy = frame["map_origin_m"]
    radius_cells = int(np.ceil(0.12 / resolution))
    yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
    free = binary_erosion(pixels != 0, structure=xx * xx + yy * yy <= radius_cells ** 2, border_value=0)
    components, _ = label(free)

    def component(x: float, y: float) -> int:
        col = int(np.floor((x - ox) / resolution))
        row = int(np.floor((y - oy) / resolution))
        if 0 <= row < components.shape[0] and 0 <= col < components.shape[1]:
            return int(components[row, col])
        return 0

    home = manifest["home"]
    home_component = component(home["x"], home["y"])
    failures = []
    count = 0
    for target in manifest["targets"]:
        for viewpoint in target["viewpoints"]:
            count += 1
            goal = viewpoint["body_goal"]
            if not home_component or component(goal["x"], goal["y"]) != home_component:
                failures.append(viewpoint["id"])
    return home_component > 0 and not failures, count, failures


def main() -> None:
    original = json.loads(SOURCE_MANIFEST.read_text())
    source_dir = (ROOT / original["assets"]["mjcf"]).parent
    source_world = source_dir / "world.xml"
    source_truth = ROOT / original["assets"]["truth"]
    assert original["scene_id"] == SOURCE_ID
    source_geoms = geom_attributes(source_world)
    cable_names = sorted(name for name in source_geoms if cable_geom(name))
    floor_names = [name for name in cable_names if "_floor_cable_" in name]
    tray_names = [name for name in cable_names if "_tray_cable_" in name]
    assert len(floor_names) == len(tray_names) == 9, (floor_names, tray_names)

    DEST.mkdir(parents=True, exist_ok=True)
    for path in source_dir.iterdir():
        if path.is_file():
            shutil.copy2(path, DEST / path.name)

    world_tree = ET.parse(DEST / "world.xml")
    world = world_tree.getroot()
    world.set("model", NEW_ID)
    worldbody = world.find("worldbody")
    assert worldbody is not None
    for geom in list(worldbody.findall("geom")):
        if cable_geom(geom.get("name", "")):
            worldbody.remove(geom)
    ET.indent(world, space="  ")
    world_tree.write(DEST / "world.xml", encoding="unicode")
    with (DEST / "world.xml").open("a") as output:
        output.write("\n")

    manifest = copy.deepcopy(original)
    manifest["scene_id"] = NEW_ID
    manifest["split"] = "development"
    manifest["variant"]["source_facilities_scene"] = SOURCE_ID
    manifest["variant"]["source_facilities_manifest"] = rel(SOURCE_MANIFEST)
    manifest["variant"]["source_facilities_manifest_sha256"] = digest(SOURCE_MANIFEST)
    manifest["variant"]["facility_spec_role"] = "source_only; this variant is derived by removing all cable geoms"
    manifest["variant"]["purpose"] = "Cable-free Bent facilities comparison; no final evaluation runs yet"
    manifest["variant"]["facilities"] = [
        item for item in original["variant"]["facilities"] if item.get("kind") != "floor_cable"
    ]
    manifest["variant"]["cable_policy"] = {
        "floor_cables": 0,
        "tray_cables": 0,
        "removed_floor_cable_count": len(floor_names),
        "removed_tray_cable_count": len(tray_names),
        "source_floor_cable_diameter_m": 0.005,
        "physical_trays_and_junction_boxes_retained": True,
    }
    manifest["variant"]["cable_crossing_verified"] = False
    for key, name in (("mjcf", "scene.xml"), ("map_pgm", "map.pgm"), ("map_yaml", "map.yaml")):
        manifest["assets"][key] = rel(DEST / name)
    for key, name in (("mjcf", "scene.xml"), ("world", "world.xml"),
                      ("map_pgm", "map.pgm"), ("map_yaml", "map.yaml")):
        manifest["assets"]["profiles"]["realistic"][key] = rel(DEST / name)
    manifest["assets"]["truth"] = rel(NEW_TRUTH)
    manifest["assets"]["floorplan"] = rel(FLOORPLAN)
    truth = json.loads(source_truth.read_text())
    truth["scene_id"] = NEW_ID
    NEW_TRUTH.write_text(json.dumps(truth, indent=2) + "\n")
    NEW_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    draw_floorplan(manifest)

    derived_geoms = geom_attributes(DEST / "world.xml")
    preserved_geoms = {name: attrs for name, attrs in source_geoms.items() if name not in cable_names}
    expected_world = ET.parse(source_world).getroot()
    expected_world.set("model", NEW_ID)
    expected_body = expected_world.find("worldbody")
    assert expected_body is not None
    for geom in list(expected_body.findall("geom")):
        if cable_geom(geom.get("name", "")):
            expected_body.remove(geom)
    actual_world = ET.parse(DEST / "world.xml").getroot()
    non_world_assets = {
        path.name: digest(path) for path in source_dir.iterdir() if path.is_file() and path.name != "world.xml"
    }
    connected, viewpoint_count, unreachable = connected_viewpoints(manifest)
    checks = {
        "removed_floor_cable_count": len(floor_names),
        "removed_tray_cable_count": len(tray_names),
        "no_cable_geoms": not any(cable_geom(name) for name in derived_geoms),
        "all_non_cable_geoms_identical": derived_geoms == preserved_geoms,
        "entire_non_cable_world_xml_identical": normalized_xml(actual_world) == normalized_xml(expected_world),
        "non_world_asset_hashes_identical": all(digest(DEST / name) == value for name, value in non_world_assets.items()),
        "same_map_bytes": all(digest(source_dir / name) == digest(DEST / name) for name in ("map.pgm", "map.yaml")),
        "same_targets_and_viewpoints": manifest["targets"] == original["targets"],
        "same_nested_inspection_sets": manifest["inspection_sets"] == original["inspection_sets"],
        "same_geometry_and_camera_candidates": manifest["geometry"] == original["geometry"] and manifest["installable_camera_candidates"] == original["installable_camera_candidates"],
        "same_truth_labels": truth["targets"] == json.loads(source_truth.read_text())["targets"],
        "home_and_viewpoints_connected_with_12cm_clearance": connected,
    }
    assert all(value for key, value in checks.items() if isinstance(value, bool)), checks
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "source_scene_id": SOURCE_ID,
        "derived_scene_id": NEW_ID,
        "source_manifest_sha256": digest(SOURCE_MANIFEST),
        "derived_manifest_sha256": digest(NEW_MANIFEST),
        "source_world_sha256": digest(source_world),
        "derived_world_sha256": digest(DEST / "world.xml"),
        "removed_geom_names": cable_names,
        "static_viewpoint_count": viewpoint_count,
        "unreachable_viewpoints": unreachable,
        "source_non_world_asset_sha256": non_world_assets,
        "checks": checks,
    }, indent=2) + "\n")
    print(rel(NEW_MANIFEST))
    print(rel(REPORT))


if __name__ == "__main__":
    main()
