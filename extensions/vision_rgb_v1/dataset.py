"""Offline-only synthetic data creation; GT never enters pipeline.py."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[2]
SCENES = {
    'I100_bent_04_facilities_01',
    'I100_bent_04_facilities_no_cable_01',
    'I100_mixed_05_facilities_01',
}
GROUP_CELL_M = 6.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference_hash(image: Image.Image) -> str:
    gray=image.convert('L').resize((9,8),Image.Resampling.BILINEAR)
    px=list(gray.get_flattened_data() if hasattr(gray,'get_flattened_data') else gray.getdata()); value=0
    for y in range(8):
        for x in range(8): value=(value<<1)|int(px[y*9+x]>px[y*9+x+1])
    return f'{value:016x}'


def group_for_target(manifest: dict, target: dict) -> str:
    """A physical wall zone; cable/no-cable Bent share one group."""
    family = manifest['layout_family']
    x, y = target['target_xy']
    return f'{family}/{math.floor(float(x)/GROUP_CELL_M)}/{math.floor(float(y)/GROUP_CELL_M)}'


def split_groups(groups: set[str], seed: int = 106) -> dict[str, str]:
    names = sorted(groups)
    rng = random.Random(seed); rng.shuffle(names)
    if len(names) < 5: raise ValueError('at least five physical groups required')
    ntrain = round(.6*len(names)); nval = round(.2*len(names))
    return {name: ('train' if i < ntrain else 'val' if i < ntrain+nval else 'test')
            for i, name in enumerate(names)}


def audit_manifest(rows: list[dict], group_split: dict[str, str]) -> dict:
    """Reject shared physical groups or exact image duplicates across partitions."""
    seen: dict[str, str] = {}
    perceptual=[]
    near=[]
    counts = {'train': 0, 'val': 0, 'test': 0}
    for row in rows:
        split = row['split']; counts[split] += 1
        groups = row['visible_groups']
        if any(group_split[g] != split for g in groups):
            raise ValueError(f'cross-partition visible target in {row["image"]}')
        digest = row['image_sha256']
        prior = seen.setdefault(digest, split)
        if prior != split: raise ValueError(f'exact image leaked into {split}: {row["image"]}')
        if row.get('perceptual_hash'):
            current=int(row['perceptual_hash'],16)
            for other, other_split, other_image in perceptual:
                if other_split != split and (current ^ other).bit_count() <= 4:
                    near.append([other_image,row['image']])
            perceptual.append((current,split,row['image']))
    return {'images_by_split': counts, 'groups_by_split': {
        key: sum(value == key for value in group_split.values()) for key in counts},
        'exact_duplicates_across_split': 0, 'cross_partition_visible_targets': 0,
        'near_duplicate_pairs_across_split': len(near),
        'near_duplicate_examples': near[:20]}


def prune_exact_duplicate_frames(rows: list[dict], out: Path) -> tuple[list[dict], dict]:
    """Keep only the first byte-identical RGB; repeated wall textures are not independent data."""
    seen={}; kept=[]; removed=[]
    for row in rows:
        digest=row['image_sha256']
        if digest not in seen:
            seen[digest]=row
            kept.append(row)
            continue
        removed.append({'image':row['image'],'same_as':seen[digest]['image'],
                        'cross_split':row['split']!=seen[digest]['split']})
        image_path=out/row['image']
        label_path=out/'detection'/'labels'/row['split']/(image_path.stem+'.txt')
        for path in (image_path,label_path): path.unlink()
        if row['classification_crop']: (out/row['classification_crop']).unlink()
    return kept,{'removed_count':len(removed),
                 'removed_cross_split':sum(x['cross_split'] for x in removed),
                 'examples':removed[:20]}


def set_world_state(world_path: Path, manifest: dict, state: str) -> None:
    """In a copied MJCF only, make every present assembly the same state."""
    if state not in ('sealed', 'missing'): raise ValueError(state)
    tree = ET.parse(world_path)
    root = tree.getroot()
    geoms = {g.get('name'): (parent, g) for parent in root.iter()
             for g in parent.findall('geom') if g.get('name')}
    template = next(g for name, (_, g) in geoms.items() if name.endswith('_continuous_seal'))
    for target in manifest['targets']:
        tid = target['id']; name = tid+'_continuous_seal'
        existing = geoms.get(name)
        if state == 'missing':
            if existing: existing[0].remove(existing[1])
            continue
        if existing: continue
        conduit = geoms.get(tid+'_conduit')
        if not conduit: raise ValueError(f'conduit absent: {tid}')
        parent, conduit_geom = conduit
        import copy
        seal = copy.deepcopy(template); seal.set('name', name)
        cpos = [float(v) for v in conduit_geom.get('pos').split()]
        normal = target['host_normal_map_xy']
        cpos[0] += .0015 * float(normal[0]); cpos[1] += .0015 * float(normal[1])
        seal.set('pos', ' '.join(f'{v:.8f}' for v in cpos))
        seal.set('quat', conduit_geom.get('quat'))
        parent.append(seal)
    tree.write(world_path, encoding='unicode')


def _camera_axes(origin: list[float], target: list[float]):
    import numpy as np
    forward = np.array(target, float) - np.array(origin, float)
    distance=np.linalg.norm(forward)
    if distance < .05: raise ValueError('camera and target are too close')
    forward /= distance
    right = np.cross(forward, [0, 0, 1])
    if np.linalg.norm(right) < 1e-6: right=np.array([0.,1.,0.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return list(right)+list(up)


def _segmentation_boxes(seg, model, target_ids: set[str]) -> dict[str, list[int]]:
    """Visible assembly union of plate, conduit and seal geom segmentation pixels."""
    import mujoco
    import numpy as np
    result = {}
    if seg.ndim != 3 or seg.shape[2] != 2: raise ValueError(f'bad segmentation shape {seg.shape}')
    for tid in target_ids:
        masks = []
        for suffix in ('plate', 'conduit', 'continuous_seal'):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{tid}_{suffix}')
            if gid >= 0:
                # MuJoCo segmentation stores [object ID, object type].
                masks.append((seg[:, :, 0] == gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
        if not masks: continue
        yy, xx = np.where(np.logical_or.reduce(masks))
        if len(xx) >= 4:
            result[tid] = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
    return result


def build(manifest_paths: list[Path], out: Path, *, per_target: int = 2,
          target_limit: int | None = None, seed: int = 106,
          fixed_plans: dict[str, Path] | None = None,
          negative_stride: int = 5) -> dict:
    """Render new current-scene RGB; store every visible assembly label.

    This generates a small offline pilot by default, not a held-out performance claim.
    """
    import mujoco
    import numpy as np
    from evaluation.final_camera.runtime import SceneRuntime
    if out.exists(): raise FileExistsError(out)
    manifests = [(p, json.loads(p.read_text())) for p in manifest_paths]
    for _, m in manifests:
        if m['scene_id'] not in SCENES or m.get('appearance_profile') != 'realistic':
            raise ValueError(f'not an allowlisted current scene: {m.get("scene_id")}')
    all_groups = {group_for_target(m, t) for _, m in manifests for t in m['targets']}
    group_split = split_groups(all_groups, seed)
    out.mkdir(parents=True)
    rows = []
    excluded_frames = []
    sources = {}
    for path, manifest in manifests:
        scene_id = manifest['scene_id']
        plan_path = (fixed_plans or {}).get(scene_id)
        plan = json.loads(plan_path.read_text()) if plan_path else None
        if plan and (plan['scene_id'] != scene_id or plan['scene_manifest_sha256'] != sha256(path)):
            raise ValueError(f'camera plan/scene mismatch: {plan_path}')
        assets = manifest['assets']['profiles']['realistic']
        sources[scene_id] = {'manifest': str(path), 'manifest_sha256': sha256(path),
                             'world_sha256': sha256(ROOT/assets['world']),
                             'scene_sha256': sha256(ROOT/assets['mjcf']),
                             'camera_plan_sha256': sha256(plan_path) if plan_path else None,
                             'derived_world_sha256': {}}
        if target_limit:
            by_split = {part: [t for t in manifest['targets'] if group_split[group_for_target(manifest,t)] == part]
                        for part in ('train','val','test')}
            targets = []
            while len(targets) < target_limit and any(by_split.values()):
                for part in ('train','val','test'):
                    if by_split[part] and len(targets) < target_limit:
                        targets.append(by_split[part].pop(0))
        else:
            targets = manifest['targets']
        for state in ('sealed', 'missing'):
            runtime = SceneRuntime(ROOT, manifest)
            try:
                set_world_state(runtime.folder/'world.xml', manifest, state)
                sources[scene_id]['derived_world_sha256'][state]=sha256(runtime.folder/'world.xml')
                sys.path.insert(0, '/microduck_ros2/microduck_sim')
                from microduck_sim.engine import load_scene_spec
                runtime.spec = load_scene_spec(str(runtime.folder/'scene.xml'))
                height = float(runtime.home_camera_origin[2])
                rng = random.Random(f'{seed}/{scene_id}/{state}')
                views = {}
                for target_index,t in enumerate(targets):
                    tid = t['id']
                    base = t['viewpoints'][0]['body_goal']
                    views[tid] = []
                    for view in range(per_target):
                        jitter = 0 if view == 0 else .06
                        origin = [float(base['x']) + rng.uniform(-jitter, jitter),
                                  float(base['y']) + rng.uniform(-jitter, jitter), height]
                        aim = list(t['host_position_map_m'])
                        cam = f'generated_{tid}_B{view}'
                        runtime.spec.worldbody.add_camera(name=cam, pos=origin,
                            xyaxes=_camera_axes(origin, aim), fovy=runtime.fovy)
                        views[tid].append((f'B{view}',cam))
                    if plan:
                        for arm in ('A0','A1','A2','A4'):
                            if arm=='A0':
                                origin=list(map(float,runtime.home_camera_origin))
                            else:
                                armplan=plan['arms'][f'fixed_{arm[1:]}']
                                assignment=armplan['target_assignment'].get(tid)
                                if not assignment: continue
                                mount=next(c for c in armplan['cameras'] if c['id']==assignment['camera_id'])
                                origin=list(map(float,mount['optical_center_map_m']))
                                origin[2]=height
                            cam=f'generated_{tid}_{arm}'
                            runtime.spec.worldbody.add_camera(name=cam,pos=origin,
                                xyaxes=_camera_axes(origin,list(t['host_position_map_m'])),fovy=runtime.fovy)
                            views[tid].append((arm,cam))
                    if negative_stride > 0 and target_index % negative_stride == 0:
                        # Look 90 degrees away from the intended assembly from
                        # the same nearby camera origin. The segmentation pass
                        # still labels any *other* assembly actually in view.
                        origin=[float(base['x']),float(base['y']),height]
                        dx=float(t['host_position_map_m'][0])-origin[0]
                        dy=float(t['host_position_map_m'][1])-origin[1]
                        direction=math.hypot(dx,dy)
                        if direction > .1:
                            aim=[origin[0]-dy/direction,origin[1]+dx/direction,
                                 float(t['host_position_map_m'][2])]
                            cam=f'generated_{tid}_N0'
                            runtime.spec.worldbody.add_camera(name=cam,pos=origin,
                                xyaxes=_camera_axes(origin,aim),fovy=runtime.fovy)
                            views[tid].append(('N0',cam))
                model = runtime.spec.compile(); runtime.model = model; runtime.set_optics()
                data = mujoco.MjData(model)
                data.qpos[:] = model.key_qpos[model.key('STAND').id]
                data.qpos[:2] = 1000.0
                mujoco.mj_forward(model, data)
                with mujoco.Renderer(model, 360, 640) as renderer:
                    for t in targets:
                        tid = t['id']
                        for view,cam in views[tid]:
                            renderer.update_scene(data, camera=cam)
                            rgb = renderer.render().copy()
                            renderer.enable_segmentation_rendering()
                            renderer.update_scene(data, camera=cam)
                            seg = renderer.render().copy()
                            renderer.disable_segmentation_rendering()
                            boxes = _segmentation_boxes(seg, model, {x['id'] for x in manifest['targets']})
                            visible_groups = sorted({group_for_target(manifest, next(x for x in manifest['targets'] if x['id']==bid)) for bid in boxes})
                            split = group_split[group_for_target(manifest,t)]
                            if any(group_split[g] != split for g in visible_groups):
                                excluded_frames.append({'scene_id':scene_id,'target_id':tid,'state':state,
                                    'view':view,'split':split,'visible_groups':visible_groups,
                                    'reason':'cross_partition_visible_target'})
                                continue
                            base_name = f'{scene_id}_{state}_{tid}_{view}'
                            imgpath = out/'detection'/'images'/split/f'{base_name}.png'
                            labelpath = out/'detection'/'labels'/split/f'{base_name}.txt'
                            imgpath.parent.mkdir(parents=True, exist_ok=True)
                            labelpath.parent.mkdir(parents=True, exist_ok=True)
                            frame=Image.fromarray(rgb,'RGB')
                            photometric={'brightness':1.0,'contrast':1.0}
                            if split=='train' and view!='B0':
                                light_rng=random.Random(f'{seed}/{base_name}/light')
                                photometric={'brightness':light_rng.uniform(.75,1.25),
                                             'contrast':light_rng.uniform(.8,1.2)}
                                frame=ImageEnhance.Brightness(frame).enhance(photometric['brightness'])
                                frame=ImageEnhance.Contrast(frame).enhance(photometric['contrast'])
                            frame.save(imgpath)
                            image_hash=difference_hash(frame)
                            lines=[]
                            for box in boxes.values():
                                x0,y0,x1,y1=box
                                lines.append(f'0 {(x0+x1)/1280:.8f} {(y0+y1)/720:.8f} {(x1-x0)/640:.8f} {(y1-y0)/360:.8f}')
                            labelpath.write_text('\n'.join(lines)+'\n')
                            if tid not in boxes:
                                rows.append({'image':str(imgpath.relative_to(out)),'image_sha256':sha256(imgpath),
                                             'perceptual_hash':image_hash,
                                             'classification_crop':None,'scene_id':scene_id,'state':state,
                                             'target_id':tid,'view':view,'split':split,'visible_groups':visible_groups,
                                             'bbox_xyxy':None,'all_visible_boxes':boxes,
                                             'annotation_source':'offline_mujoco_segmentation',
                                             'photometric':photometric,
                                             'target_visible':False})
                                continue
                            x0,y0,x1,y1=boxes[tid]
                            if split=='train' and view!='B0':
                                # Robustness to detector localization error; test crops stay untouched.
                                local=random.Random(f'{seed}/{base_name}/crop')
                                dx=(x1-x0)*local.uniform(-.08,.08)
                                dy=(y1-y0)*local.uniform(-.08,.08)
                                scale=local.uniform(.92,1.08)
                                cx=(x0+x1)/2+dx;cy=(y0+y1)/2+dy
                                halfw=(x1-x0)*scale/2;halfh=(y1-y0)*scale/2
                                x0,y0,x1,y1=cx-halfw,cy-halfh,cx+halfw,cy+halfh
                            margin=.18*max(x1-x0,y1-y0)
                            crop = frame.crop((max(0,int(x0-margin)),max(0,int(y0-margin)),
                                                min(640,math.ceil(x1+margin)),min(360,math.ceil(y1+margin))))
                            side=max(crop.size)
                            from PIL import ImageOps
                            crop=ImageOps.pad(crop,(side,side),color=(114,114,114)).resize((224,224))
                            clsdir=out/'classification'/split/state
                            clsdir.mkdir(parents=True,exist_ok=True)
                            clspath=clsdir/f'{base_name}.png';crop.save(clspath)
                            rows.append({'image':str(imgpath.relative_to(out)),'image_sha256':sha256(imgpath),
                                         'perceptual_hash':image_hash,
                                         'classification_crop':str(clspath.relative_to(out)),
                                         'scene_id':scene_id,'state':state,'target_id':tid,'view':view,
                                         'split':split,'visible_groups':visible_groups,
                                         'bbox_xyxy':boxes[tid],'all_visible_boxes':boxes,
                                         'annotation_source':'offline_mujoco_segmentation',
                                         'photometric':photometric,
                                         'target_visible':True})
            finally: runtime.close()
    (out/'detection'/'dataset.yaml').write_text('path: '+str((out/'detection').resolve())+
        '\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: penetration_assembly\n')
    rows,duplicates=prune_exact_duplicate_frames(rows,out)
    audit = audit_manifest(rows, group_split)
    report={'schema_version':1,'issue':'PRE-106','dataset_policy':'current Bent/Mixed synthetic; GT offline labels only',
            'sources':sources,'split_seed':seed,'physical_group_cell_m':GROUP_CELL_M,
            'near_views_per_target':per_target,'off_axis_negative_stride':negative_stride,
            'group_split':group_split,'rows':rows,
            'excluded_frames':excluded_frames,'duplicate_pruning':duplicates,'audit':audit}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-target',type=int,default=2)
    p.add_argument('--seed', type=int, default=106)
    p.add_argument('--target-limit',type=int)
    p.add_argument('--negative-stride',type=int,default=5,help='0 disables off-axis challenge views')
    p.add_argument('--camera-plan',action='append',default=[],metavar='SCENE_ID=PATH')
    args=p.parse_args()
    plans={}
    for spec in args.camera_plan:
        scene,path=spec.split('=',1)
        plans[scene]=Path(path)
    report=build(args.manifest,args.out,per_target=args.per_target,target_limit=args.target_limit,
                 fixed_plans=plans,negative_stride=args.negative_stride,seed=args.seed)
    print(json.dumps({'output':str(args.out),'images':len(report['rows']),'audit':report['audit']}))


if __name__ == '__main__': main()
