"""Acquire PRE-96 fixed rotating-camera RGB from a pinned irregular manifest.

The chosen camera poses use known target geometry only. Ground-truth labels are
never opened. A0 is calibrated at the robot STAND home optical center.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('MUJOCO_GL','egl')
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
from .runtime import SceneRuntime

ROOT = Path(__file__).resolve().parents[2]

def atomic(path, data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,path)

def axes(origin,target):
    import numpy as np
    forward=np.asarray(target,dtype=float)-np.asarray(origin,dtype=float)
    distance=float(np.linalg.norm(forward))
    if distance<.05: raise ValueError('camera too close to target')
    horizontal=math.hypot(float(forward[0]),float(forward[1]))
    if horizontal<1e-6: raise ValueError('vertical camera aim unstable')
    yaw=math.atan2(float(forward[1]),float(forward[0])); pitch=math.atan2(float(forward[2]),horizontal)
    forward/=distance
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    return list(right)+list(up),yaw,pitch

def corrected_plan(manifest,manifest_sha,height,source_plan_sha,fovy=45.0):
    from copy import deepcopy
    from evaluation.irregular_ufad.cameras import build_plan
    working=deepcopy(manifest)
    excluded=[]
    retained=[]
    for mount in working['installable_camera_candidates']:
        mount['z']=height
        # A 2 cm optical housing clearance against scene-derived static boxes.
        collision=any(all(box['min'][i]-.02 < mount[k] < box['max'][i]+.02
                          for i,k in enumerate(('x','y','z')))
                      for box in manifest['geometry']['occluder_boxes_map_m'])
        if collision: excluded.append(mount['id'])
        else: retained.append(mount)
    working['installable_camera_candidates']=retained
    plan=build_plan(working,manifest_sha,{'fovy_deg':fovy})
    plan.update(version='pre96_common_stand_height_v1',source_camera_plan_sha256=source_plan_sha,
        candidate_height_override_m=height,candidate_snapshot=retained,
        excluded_candidate_ids=excluded,candidate_clearance_m=.02,
        candidate_clearance_scope='manifest static AABB test, not full dynamic equipment installation certification',
        human_calibrated=False,threshold_status='development_provisional')
    return plan

def choose_mount(plan,manifest,arm,tid,origin):
    from evaluation.irregular_ufad.cameras import estimate_view
    target=next(t for t in manifest['targets'] if t['id']==tid)
    if arm=='A0':
        return {'id':'entry_home','optical_center_map_m':list(origin)}, {'eligible':None,'reason':'entry_baseline_all_targets'}, False
    armplan=plan['arms']['fixed_'+arm[1:]]
    candidates=armplan['cameras']
    assigned=armplan['target_assignment'].get(tid)
    if assigned:
        cam=next(c for c in candidates if c['id']==assigned['camera_id'])
        return cam,assigned,False
    # Try a physically aimable selected mount even when the eligibility estimate
    # rejects it. This prevents a screening false negative from hiding RGB data.
    ranked=[]
    for cam in candidates:
        xyz=cam['optical_center_map_m']
        _,yaw,pitch=axes(xyz,target['host_position_map_m'])
        optics=plan['optics_and_eligibility']
        if not optics['yaw_limits_rad'][0]<=yaw<=optics['yaw_limits_rad'][1] or not optics['pitch_limits_rad'][0]<=pitch<=optics['pitch_limits_rad'][1]: continue
        mount=dict(zip(('x','y','z'),xyz))
        estimate=estimate_view(mount,target,manifest['geometry']['occluder_boxes_map_m'],optics)
        center=target['host_position_map_m']; normal=target['host_normal_map_xy']
        front=sum((xyz[i]-center[i])*normal[i] for i in (0,1))
        distance=math.dist(xyz,center)
        key=(front>0,estimate.get('clear_sample_fraction',0),-distance,cam['id'])
        ranked.append((key,cam,estimate))
    if not ranked: return None,{'eligible':False,'reason':'no_physically_aimable_camera'},True
    _,cam,estimate=max(ranked,key=lambda x:x[0])
    return cam,estimate,True

def main():
    import mujoco
    import numpy as np
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--camera-plan',type=Path,required=True)
    p.add_argument('--arm',choices=['A0','A1','A2','A4'],required=True)
    p.add_argument('--count',type=int,choices=[25,50,100],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--image-id',default=os.environ.get('UFAD_RUNTIME_IMAGE_ID'))
    p.add_argument('--protocol',type=Path,default=Path(os.environ.get('UFAD_FINAL_PROTOCOL',ROOT/'config/public_protocol.json')))
    args=p.parse_args()
    if args.out.exists() and any(args.out.iterdir()): raise ValueError('output directory must be new/empty')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.protocol.exists():
        (args.out/'protocol_snapshot.json').write_bytes(args.protocol.read_bytes())
    scene=json.loads(args.manifest.read_text());manifest_sha=sha256(args.manifest)
    original=json.loads(args.camera_plan.read_text())
    if original['scene_manifest_sha256']!=manifest_sha: raise ValueError('camera plan scene SHA mismatch')
    ids=scene['inspection_sets'][str(args.count)]
    if len(ids)!=args.count or len(ids)!=len(set(ids)): raise ValueError('invalid fixed inspection set')
    if scene['split'] not in ('development','evaluation'):raise ValueError('unknown scene split')
    assets=scene['assets']['profiles']['realistic']
    source={'manifest_path':str(args.manifest),'manifest_sha256':manifest_sha,
            'protocol_sha256':sha256(args.protocol) if args.protocol.exists() else None,
            'protocol_path':'protocol_snapshot.json' if args.protocol.exists() else None,
            'camera_plan_path':str(args.camera_plan),'camera_plan_sha256':sha256(args.camera_plan)}
    for key,asset in [('world','world'),('mjcf','mjcf'),('map_yaml','map_yaml'),('map_pgm','map_pgm')]:
        source[key+'_path']=str(ROOT/assets[asset]);source[key+'_sha256']=sha256(ROOT/assets[asset])
    start=time.monotonic()
    result={'schema_version':1,'pipeline':'fixed_rgb_acquisition','trial_id':os.environ.get('UFAD_TRIAL_ID',args.out.name),'scene_id':scene['scene_id'],
      'split':scene['split'],'method':args.arm,'requested_count':len(ids),'requested_target_ids':ids,
      'status':'running','source':source,'runtime':{'image_id':args.image_id,'ros_domain_id':None,
      'started_at_utc':datetime.now(timezone.utc).isoformat(),'finished_at_utc':None,
      'code_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),Path(__file__).with_name('runtime.py'),
                    ROOT/'evaluation/irregular_ufad/cameras.py'] }},
      'timing':{'wall_s':None,'sim_s':None,'modeled_operational_s':None,'planning_s':None,'inference_s':None},
      'travel_m':None,'return_home':{'attempted':False,'succeeded':None,'reason':'fixed_camera'},
      'human_calibrated':False,'targets':[{'target_id':tid,'navigation_status':'not_applicable',
      'capture_status':'pending','prediction':None,'confidence':None,'reason':None,'image_path':None,
      'image_sha256':None,'human_label':None,'human_reason':None,'attempts':[]} for tid in ids]}
    atomic(args.out/'result.json',result)
    runtime=None
    try:
        runtime=SceneRuntime(ROOT,scene)
        origin=runtime.home_camera_origin
        planning_start=time.monotonic()
        plan=original
        if abs(plan.get('candidate_height_override_m', -1)-float(origin[2]))>1e-6:
            raise ValueError('released camera height differs from measured STAND optical center')
        if abs(plan['optics_and_eligibility']['fovy_deg']-runtime.fovy)>1e-6:
            raise ValueError('released camera FOV differs from robot camera')
        result['timing']['planning_s']=time.monotonic()-planning_start
        atomic(args.out/'camera_plan_used.json',plan)
        source['camera_plan_used_path']='camera_plan_used.json';source['camera_plan_used_sha256']=sha256(args.out/'camera_plan_used.json')
        targets={t['id']:t for t in scene['targets']}
        selected={}
        for row in result['targets']:
            tid=row['target_id']; target=targets[tid]
            cam,estimate,fallback=choose_mount(plan,scene,args.arm,tid,origin)
            row.update(placement_prediction=estimate,geometry_fallback=fallback)
            if cam is None:
                row.update(capture_status='not_captured',prediction='unassessable',reason='no_physically_aimable_camera');continue
            xyz=cam['optical_center_map_m'];xyaxes,yaw,pitch=axes(xyz,target['host_position_map_m'])
            limits=plan['optics_and_eligibility']
            if not limits['pitch_limits_rad'][0]<=pitch<=limits['pitch_limits_rad'][1]:
                row.update(capture_status='not_captured',prediction='unassessable',reason='rotation_limit');continue
            name='final_fixed_'+tid
            runtime.spec.worldbody.add_camera(name=name,pos=list(xyz),xyaxes=xyaxes,fovy=runtime.fovy)
            selected[tid]=(name,cam,yaw,pitch)
        runtime.model=runtime.spec.compile();runtime.set_optics()
        runtime.data=mujoco.MjData(runtime.model)
        runtime.data.qpos[:]=runtime.model.key_qpos[runtime.model.key('STAND').id]
        runtime.data.qpos[:2]=1000.0
        mujoco.mj_forward(runtime.model,runtime.data)
        (args.out/'images').mkdir(exist_ok=True)
        focal=360/(2*math.tan(math.radians(runtime.fovy)/2))
        intrinsics={'width':640,'height':360,'fovy_deg':runtime.fovy,'fx':focal,'fy':focal,
                    'cx':320.0,'cy':180.0,'near_m':.02,'far_m':15.0,'encoding':'rgb8'}
        result.update(optics=intrinsics,home_head_optical_center_map_m=origin.tolist(),
            lighting='unchanged source world and scene headlight; simulator robot excluded for fixed sensor',
            camera_schedule={'status':'operational_time_not_measured','rotation_speed_rad_s':None,
                             'settling_s':None,'exposure_s':None,'parallel_cameras':True},
            snapshot_note='static rendered evidence, not dynamic robot or measured camera operating duration')
        result['runtime']['mujoco_version']=mujoco.__version__
        result['runtime']['scene_asset_hashes']={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/assets['mjcf']).parent.iterdir() if p.is_file()}
        with mujoco.Renderer(runtime.model,360,640) as renderer:
            for row in result['targets']:
                tid=row['target_id']
                if tid not in selected: continue
                name,cam,yaw,pitch=selected[tid];cid=runtime.model.camera(name).id
                camera={'camera_position_map_m':runtime.data.cam_xpos[cid].tolist(),
                        'camera_rotation_map_rowmajor':runtime.data.cam_xmat[cid].tolist(),
                        'camera_fovy_deg':runtime.fovy,'intrinsics':intrinsics,'yaw_rad':yaw,'pitch_rad':pitch,
                        'frame':'map','pose_source':'mujoco_cam_xpos_xmat_same_render_state'}
                if not np.allclose(camera['camera_position_map_m'],cam['optical_center_map_m'],atol=1e-9): raise ValueError('fixed optical center moved')
                renderer.update_scene(runtime.data,camera=name)
                path=args.out/'images'/f'{tid}.png';Image.fromarray(renderer.render().copy(),'RGB').save(path)
                plate_center=runtime.data.geom_xpos[runtime.model.geom(tid+'_plate').id].tolist()
                attempt={'attempt_index':0,'viewpoint_id':cam['id'],'navigation_status':'not_applicable',
                         'capture_status':'captured','prediction':None,'confidence':None,'reason':'assessment_pending',
                         'image_path':f'images/{tid}.png','image_sha256':sha256(path),'camera':camera,'camera_intrinsics':intrinsics,
                         'image_meta':{'camera_pose':camera},
                         'target_identity':{'geom_name':tid+'_plate','plate_center_map_m':plate_center,'manifest_host_center_map_m':targets[tid]['host_position_map_m'],
                                            'center_difference_m':math.dist(plate_center,targets[tid]['host_position_map_m'])},
                         'captured_at_utc':datetime.now(timezone.utc).isoformat()}
                row.update(capture_status='captured',prediction=None,reason='assessment_pending',
                           image_path=attempt['image_path'],image_sha256=attempt['image_sha256'],attempts=[attempt])
                atomic(args.out/'result.json',result)
        result['status']='completed'
    except Exception as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result['runtime']['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        result['timing']['wall_s']=time.monotonic()-start
        atomic(args.out/'result.json',result)
        if runtime: runtime.close()
    print(json.dumps({'output':str(args.out),'captured':sum(r['capture_status']=='captured' for r in result['targets']),
                      'requested':len(ids),'status':result['status']}))

if __name__=='__main__':main()
