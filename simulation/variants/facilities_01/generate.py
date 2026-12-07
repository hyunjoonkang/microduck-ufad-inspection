#!/usr/bin/env python3
"""Build isolated facilities variants; never overwrite evaluation assets."""
from __future__ import annotations
import copy
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, label

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SPEC = ROOT / 'config/variants/bent_facilities_01.json'
OUT = HERE / 'generated/realistic'
MANIFEST = ROOT / 'config/variants/I100_bent_04_facilities_01_manifest.json'
REPORT = ROOT / 'runs/open_facilities_01_verification'


def fmt(values):
    return ' '.join(f'{v:.6f}'.rstrip('0').rstrip('.') if v else '0' for v in values)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global SPEC, OUT, MANIFEST, REPORT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,default=SPEC)
    args=parser.parse_args()
    SPEC=args.spec if args.spec.is_absolute() else ROOT/args.spec
    cfg = json.loads(SPEC.read_text())
    OUT=ROOT/'simulation/variants'/SPEC.stem/'generated/realistic'
    MANIFEST=ROOT/'config/variants'/(cfg['scene_id']+'_manifest.json')
    REPORT=ROOT/'runs'/(SPEC.stem+'_verification')
    source_path = ROOT / cfg['source_manifest']
    source = json.loads(source_path.read_text())
    m = copy.deepcopy(source)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    folder = (ROOT / source['assets']['mjcf']).parent
    for p in folder.iterdir():
        if p.is_file():
            shutil.copyfile(p, OUT / p.name)
    tree = ET.parse(OUT / 'world.xml')
    world = tree.getroot()
    world.set('model', cfg['scene_id'])
    body = world.find('worldbody')
    inventory = []
    physical = []

    def box(name, center, dims, color, *, collision=True, kind='equipment'):
        attrs = {'name': name, 'type': 'box', 'pos': fmt(center),
                 'size': fmt([d / 2 for d in dims]), 'rgba': color,
                 'group': '0' if collision else '1',
                 'contype': '1' if collision else '0',
                 'conaffinity': '1' if collision else '0'}
        ET.SubElement(body, 'geom', attrs)
        lo = [p - d / 2 for p, d in zip(center, dims)]
        hi = [p + d / 2 for p, d in zip(center, dims)]
        item = {'id': name, 'kind': kind, 'min': lo, 'max': hi, 'collision': collision}
        inventory.append(item)
        if collision:
            physical.append(item)
        return item

    for net in cfg['networks']:
        nid = net['id']
        a = 0 if net['axis'] == 'x' else 1
        b = 1 - a
        sign = net['sign']
        dist, term, inlet = net['distribution'], net['termination'], net['inlet']
        axial, transverse, height = cfg['box_dimensions_m']
        width, top = cfg['tray_width_m'], cfg['tray_height_m']
        bottom, side = cfg['tray_bottom_thickness_m'], cfg['tray_side_thickness_m']
        tray_end = dist[a] - sign * axial / 2
        length = abs(tray_end - inlet[a])
        center = list(inlet) + [bottom / 2]
        center[a] = (tray_end + inlet[a]) / 2
        dims = [width, width, bottom]
        dims[a] = length
        box(f'facility_{nid}_tray_bottom', center, dims, '0.20 0.31 0.37 1', kind='tray')
        for k in (-1, 1):
            c = center.copy(); c[b] += k * (width - side) / 2; c[2] = (top + bottom) / 2
            d = dims.copy(); d[b] = side; d[2] = top - bottom
            box(f'facility_{nid}_tray_side_{k}', c, d, '0.25 0.37 0.43 1', kind='tray')
        # Three raised cables inside the connected U tray; not a disconnected decoration.
        for k in range(cfg['cable_count_per_branch']):
            offset = (k - 1) * cfg['cable_center_pitch_m']
            p = list(inlet) + [bottom + .0025]
            q = dist.copy() + [bottom + .0025]
            p[b] += offset; q[b] += offset
            ET.SubElement(body, 'geom', {'name': f'facility_{nid}_tray_cable_{k}', 'type': 'capsule',
                'fromto': fmt(p + q), 'size': '.0025', 'rgba': '0.19 0.15 0.23 1',
                'group': '1', 'contype': '0', 'conaffinity': '0'})
        for label_name, xy in [('distribution', dist), ('termination', term)]:
            d = [transverse, transverse, height]; d[a] = axial
            box(f'facility_{nid}_{label_name}', xy + [height / 2], d,
                '0.49 0.55 0.57 1', kind='junction_box')
            # Lid / fasteners are visual only and use the same physical box.
            box(f'facility_{nid}_{label_name}_lid', xy + [height + .0008],
                [d[0] - .012, d[1] - .012, .001], '0.64 0.68 0.69 1', collision=False, kind='lid')
        radius = cfg['cable_diameter_m'] / 2
        for k in range(cfg['cable_count_per_branch']):
            offset = (k - 1) * cfg['cable_center_pitch_m']
            p = dist.copy() + [radius]; p[a] += sign * axial / 2; p[b] += offset
            q = term.copy() + [radius]; q[a] -= sign * axial / 2; q[b] += offset
            name = f'facility_{nid}_floor_cable_{k + 1}'
            ET.SubElement(body, 'geom', {'name': name, 'type': 'capsule', 'fromto': fmt(p + q),
                'size': fmt([radius]), 'rgba': ['0.40 0.22 0.48 1', '0.20 0.25 0.31 1', '0.40 0.22 0.48 1'][k],
                'friction': fmt(cfg['cable_friction']), 'group': '0', 'contype': '1', 'conaffinity': '1'})
            item = {'id': name, 'kind': 'floor_cable', 'from': p, 'to': q, 'radius': radius,
                    'min': [min(x, y) - radius for x, y in zip(p, q)],
                    'max': [max(x, y) + radius for x, y in zip(p, q)],
                    'collision': True, 'excluded_from_2d_map': True}
            inventory.append(item)
        # A non-target wall inlet face. The source target IDs are not changed.
        c = inlet.copy() + [.24]; c[a] += sign * .031
        d = [.32, .32, .16]; d[a] = .002
        box(f'facility_{nid}_inlet_face', c, d, '0.24 0.34 0.37 1', collision=False, kind='supply_inlet_marker')

    for k, xy in enumerate(cfg['service_boxes_xy'], 1):
        dims = cfg['service_box_dimensions_m']
        box(f'facility_service_box_{k}', xy + [dims[2] / 2], dims, '0.50 0.53 0.54 1', kind='service_box')
        box(f'facility_service_box_{k}_lid', xy + [dims[2] + .001],
            [dims[0] - .012, dims[1] - .012, .001], '0.65 0.67 0.67 1', collision=False, kind='lid')
    for j, xy in enumerate(cfg['diffuser_centers_xy'], 1):
        for k in range(cfg['diffuser_slot_count']):
            center = [xy[0] - .18 + .12 * k, xy[1], cfg['diffuser_underside_z_m']]
            box(f'facility_diffuser_{j}_slot_{k}', center, [.055, .25, .002], '0.17 0.19 0.20 1',
                collision=False, kind='diffuser_slot_visual_only')

    # Extend the existing conduit, retaining the same host opening and seal mesh.
    for target in m['targets']:
        tid = target['id']; x, y, z = target['host_position_map_m']; nx, ny = target['host_normal_map_xy']
        back, front = cfg['conduit_back_from_host_m'], cfg['conduit_front_from_host_m']
        center = [x + nx * (front + back) / 2, y + ny * (front + back) / 2, z]
        g = body.find(f"geom[@name='{tid}_conduit']")
        assert g is not None
        g.set('pos', fmt(center)); g.set('size', fmt([.025, (front - back) / 2]))
        ends = [[x + nx * e, y + ny * e, z] for e in (back, front)]
        lo = [min(v[i] for v in ends) - (.025 if i == 2 or (i == 0 and ny) or (i == 1 and nx) else 0) for i in range(3)]
        hi = [max(v[i] for v in ends) + (.025 if i == 2 or (i == 0 and ny) or (i == 1 and nx) else 0) for i in range(3)]
        item = {'id': f'{tid}_conduit', 'kind': 'extended_conduit', 'min': lo, 'max': hi, 'collision': True}
        physical.append(item)

    ET.indent(world, space='  ')
    tree.write(OUT / 'world.xml', encoding='unicode')
    with (OUT / 'world.xml').open('a') as f: f.write('\n')
    grid = np.array(Image.open(ROOT / source['assets']['map_pgm']))[::-1] == 0
    res = m['coordinate_frames']['map_resolution_m']; ox, oy = m['coordinate_frames']['map_origin_m']

    def raster_box(item, dest):
        x0, y0, _ = item['min']; x1, y1, _ = item['max']
        c0=max(0,math.floor((x0-ox)/res)); c1=min(dest.shape[1],math.ceil((x1-ox)/res))
        r0=max(0,math.floor((y0-oy)/res)); r1=min(dest.shape[0],math.ceil((y1-oy)/res))
        dest[r0:r1,c0:c1] = True

    for item in physical: raster_box(item, grid)
    Image.fromarray(np.where(grid[::-1], 0, 254).astype('uint8')).save(OUT / 'map.pgm')
    # Derived layout is an experimental variant, never a new held-out family.
    m['scene_id'] = cfg['scene_id']
    m['split'] = 'development'
    m['layout_family'] = source['layout_family']
    m['variant'] = {'source_scene': source['scene_id'], 'source_manifest_sha256': sha(source_path),
        'purpose': cfg['status'], 'is_final_evaluation': False, 'derived_from_evaluation_layout': True,
        'do_not_train_or_tune_final_evaluation_on_this_variant': True,
        'facility_spec': rel(SPEC), 'facilities': inventory,
        'extended_conduit_count': len(m['targets']), 'conduit_front_from_host_m': cfg['conduit_front_from_host_m'],
        'navigation_verified': False, 'cable_crossing_verified': False}
    m['geometry']['occluder_boxes_map_m'].extend({k:i[k] for k in ('id','min','max')} for i in physical)
    # Keep only previously legal fixed-camera mounts that remain clear after the addition.
    r = math.ceil(.17 / res); yy,xx = np.ogrid[-r:r+1,-r:r+1]
    safe = binary_erosion(~grid, structure=xx*xx+yy*yy <= (.17/res)**2, border_value=0)
    m['installable_camera_candidates'] = [c for c in m['installable_camera_candidates']
        if safe[math.floor((c['y']-oy)/res),math.floor((c['x']-ox)/res)]]
    truth_path = MANIFEST.with_name(cfg['scene_id'] + '_truth.json')
    truth = json.loads((ROOT / source['assets']['truth']).read_text()); truth['scene_id'] = cfg['scene_id']
    truth_path.write_text(json.dumps(truth, indent=2)+'\n')
    for k,name in [('mjcf','scene.xml'),('map_pgm','map.pgm'),('map_yaml','map.yaml')]:
        m['assets'][k] = rel(OUT / name)
    m['assets']['profiles']['realistic'] = {k:rel(OUT / n) for k,n in
        [('mjcf','scene.xml'),('world','world.xml'),('map_pgm','map.pgm'),('map_yaml','map.yaml')]}
    m['assets']['truth'] = rel(truth_path)
    m['assets']['floorplan'] = rel(OUT.parent / 'floorplan.png')
    MANIFEST.write_text(json.dumps(m,indent=2)+'\n')

    # Static accessibility twice: low cables ignored in operational map, then
    # conservatively blocked to prove that bypass paths remain available.
    checks=[]
    for case in ('operational_map', 'cables_blocked_bypass'):
        occupied=grid.copy()
        if case.endswith('bypass'):
            for item in inventory:
                if item['kind']=='floor_cable': raster_box(item,occupied)
        r=math.ceil(.12/res); yy,xx=np.ogrid[-r:r+1,-r:r+1]
        safe=binary_erosion(~occupied,structure=xx*xx+yy*yy<=r*r,border_value=0)
        components,_=label(safe)
        def at(x,y): return int(components[math.floor((y-oy)/res),math.floor((x-ox)/res)])
        home_component=at(m['home']['x'],m['home']['y'])
        bad=[v['id'] for t in m['targets'] for v in t['viewpoints']
             if not home_component or at(v['body_goal']['x'],v['body_goal']['y']) != home_component]
        checks.append({'case':case,'home_component':home_component,'clearance_m':.12,
                       'viewpoint_count':sum(len(t['viewpoints']) for t in m['targets']),
                       'unreachable_viewpoints':bad,'passed':home_component>0 and not bad})
    # Diagram from the actual resulting occupancy, with low cables drawn separately.
    img=Image.fromarray(np.where(grid[::-1],40,245).astype('uint8')).convert('RGB')
    draw=ImageDraw.Draw(img)
    def pixel(x,y): return ((x-ox)/res,grid.shape[0]-(y-oy)/res)
    for t in m['targets']:
        x,y=pixel(*t['target_xy']); draw.ellipse((x-2,y-2,x+2,y+2),fill='#df7a35')
    for item in inventory:
        if item['kind']=='floor_cable': draw.line([pixel(*item['from'][:2]),pixel(*item['to'][:2])],fill='#b549c7',width=2)
    img.save(OUT.parent / 'floorplan.png')
    (REPORT/'generation_checks.json').write_text(json.dumps({'checks':checks,
        'source_manifest_sha256':sha(source_path),'manifest':rel(MANIFEST),
        'physical_additions_count':len(physical)-len(m['targets']),
        'floor_cable_count':sum(i['kind']=='floor_cable' for i in inventory),
        'camera_candidates_before':len(source['installable_camera_candidates']),
        'camera_candidates_after':len(m['installable_camera_candidates']),
        'preserved_target_metadata':m['targets']==source['targets'],
        'preserved_inspection_sets':m['inspection_sets']==source['inspection_sets']},indent=2)+'\n')
    assert all(c['passed'] for c in checks), checks
    print(rel(MANIFEST))
    print(json.dumps(checks))


if __name__=='__main__': main()
