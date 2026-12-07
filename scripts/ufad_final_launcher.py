#!/usr/bin/env python3
"""Isolated acquisition-only B mission. RGB assessment is an explicit offline step."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get('UFAD_SIM_IMAGE', 'microduck-ufad:runtime')
NAV = ROOT/'scripts/nav2_pre75_lookahead025.yaml'
NAV_SHA = '0ab4fb9fadf5b0b5913fad3ee00d24f51bef9b9c779bcb079aa64c93a86d0395'
ROBOT = '/opt/microduck_rl/src/mjlab_microduck/robot/microduck'
PYTHON = '/microduck_ros2/.pixi/envs/ci/bin/python'
TERMINATION_SIGNAL = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n'); temp.replace(path)


def command(args, *, log=None, timeout=None, check=True):
    if log:
        with Path(log).open('w') as file:
            result=subprocess.run(args,stdout=file,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    else:
        result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(f'Command exited {result.returncode}: {args[:5]}; '+(str(log) if log else result.stderr[-2000:]))
    return result.stdout.strip() if result.stdout is not None else result.returncode


def resolve_asset(value):
    path=(ROOT/value).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f'asset not in project or absent: {value}')
    return path


def resolve_inputs(manifest_path, count, targets):
    path=Path(manifest_path).resolve(); manifest=json.loads(path.read_text())
    by_id={row['id']:row for row in manifest['targets']}
    smoke=bool(targets)
    if smoke:
        if manifest.get('split') != 'development':
            raise ValueError('explicit subset smoke is development only')
        ids=list(targets)
    else:
        ids=manifest.get('inspection_sets',{}).get(str(count))
        if not isinstance(ids,list) or len(ids)!=count:
            raise ValueError('manifest does not contain the requested frozen inspection set')
    if len(set(ids))!=len(ids) or set(ids)-by_id.keys():
        raise ValueError('duplicate or unknown target ids')
    if any(abs(float(manifest['home'][k]))>1e-8 for k in ('x','y','yaw')):
        raise ValueError('nonzero home requires a verified simulator reset adapter')
    profile=manifest['assets']['profiles']['realistic']
    assets={k:resolve_asset(profile[k]) for k in ('mjcf','world','map_yaml','map_pgm')}
    if len({p.parent for p in assets.values()}) != 1:
        raise ValueError('scene/map must be in same frozen asset folder')
    return manifest,ids,assets,smoke


def canonicalize(out, result, launcher_error=None):
    path=out/'mission.json'
    if not path.exists():
        result['status']='failed'; result['reason']=launcher_error or 'mission_did_not_start'
        for row in result['targets']:
            row['reason']=result['reason']; row['navigation_status']='not_attempted'
        return result
    mission=json.loads(path.read_text())
    result['raw_mission_path']=str(path)
    result['raw_mission_sha256']=sha(path)
    raw_status=mission.get('status')
    result['status']=('cancelled' if raw_status=='cancelled_by_operator' else
                      'failed' if launcher_error or raw_status=='infrastructure_or_planning_failed' else 'completed')
    result['reason']=launcher_error or mission.get('error') or mission.get('stop_reason')
    result['mission_outcome']=raw_status
    result['planned_order']=mission.get('planned_order',[])
    result['start_pose']=mission.get('start_pose')
    result['final_pose']=mission.get('final_pose')
    result['time_budget']=mission.get('time_budget')
    result['timing'].update(wall_s=mission.get('wall_elapsed_s'),sim_s=mission.get('sim_elapsed_s'),
                            planning_s=mission.get('plan_compute_s'),inference_s=mission.get('inference_wall_s'))
    result['travel_m']=mission.get('actual_path_length_m')
    result['possible_fall_by_imu']=mission.get('possible_fall_by_imu')
    result['min_imu_up_z']=mission.get('min_imu_up_z')
    result['contact_count']=None
    home=mission.get('return_home',{})
    result['return_home']={'attempted':not home.get('status','not_attempted').startswith('not_attempted'),
                           'succeeded':None if home.get('status') in ('in_progress','unknown') or home.get('status','not_attempted').startswith('not_attempted') else home.get('status')=='succeeded',
                           'reason':home.get('status'),'raw':home}
    for row in result['targets']:
        entry=mission['targets'][row['target_id']]
        row['navigation_status']=entry.get('navigation_goal_result','not_attempted')
        row['capture_status']='captured' if entry.get('image') else 'not_captured'
        row['reason']=entry.get('assessment',{}).get('reason') or entry.get('capture_error') or (launcher_error or mission.get('error') or mission.get('stop_reason') if entry.get('status') in ('pending','not_visited_after_failure','navigating') else None) or entry.get('status')
        for attempt in entry.get('view_attempts',[]):
            image=attempt.get('image'); assessment=attempt.get('assessment',{})
            nav_timing=attempt.get('navigation',{}); capture_timing=attempt.get('capture_timing',{})
            wall_parts=[v for v in (nav_timing.get('wall_elapsed_s'),capture_timing.get('capture_and_assessment_wall_s')) if v is not None]
            sim_parts=[v for v in (nav_timing.get('sim_elapsed_s'),capture_timing.get('capture_and_assessment_sim_s')) if v is not None]
            normalized={'attempt_index':attempt['attempt_index'],'viewpoint_id':attempt.get('viewpoint_id'),
                        'navigation_status':attempt.get('navigation',{}).get('status','not_attempted'),
                        'capture_status':'captured' if image else 'not_captured',
                        'prediction':assessment.get('prediction'),'confidence':assessment.get('confidence'),
                        'reason':assessment.get('reason') or attempt.get('reason'),
                        'image_path':str(out/image['path']) if image else None,
                        'image_sha256':sha(out/image['path']) if image else None,
                        'camera':image.get('camera_geometry') if image else None,
                        'image_meta':image, 'navigation':attempt.get('navigation'),
                        'inference':assessment,
                        'timing':{'wall_s':sum(wall_parts) if wall_parts else None,
                                  'sim_s':sum(sim_parts) if sim_parts else None,
                                  'navigation_wall_s':nav_timing.get('wall_elapsed_s'),
                                  'capture_wall_s':capture_timing.get('capture_wall_s'),
                                  'capture_and_assessment_time_included':bool(capture_timing) if image else None,
                                  'inference_s':assessment.get('wall_s')},
                        'travel_m':attempt.get('navigation',{}).get('path_length_m')}
            row['attempts'].append(normalized)
        if entry.get('image'):
            image=entry['image']; assessment=entry.get('assessment',{})
            row.update(image_path=str(out/image['path']),image_sha256=sha(out/image['path']),
                       prediction=assessment.get('prediction','unassessable'),confidence=assessment.get('confidence'),
                       camera=image.get('camera_geometry'))
        row['raw_navigation_attempts']=entry.get('attempts',[])
    return result


def launch(args):
    if Path('/.dockerenv').exists(): raise ValueError('Run on Ubuntu host, outside Docker')
    manifest,ids,assets,smoke=resolve_inputs(args.manifest,args.count,args.targets)
    ledger_path=None  # Public reproduction uses the released frozen manifests.
    out=Path(args.out).resolve()
    if out.exists() and any(out.iterdir()): raise ValueError('Output must be a new empty directory')
    if not out.is_relative_to(ROOT/'runs'): raise ValueError('Output must be under project runs/')
    out.mkdir(parents=True,exist_ok=True)
    protocol=ROOT/'config/public_protocol.json'
    if protocol.exists(): shutil.copy2(protocol,out/'protocol_snapshot.json')
    source={'manifest_path':str(Path(args.manifest).resolve()),'manifest_sha256':sha(args.manifest),
            'scene_path':str(assets['mjcf']),'scene_sha256':sha(assets['mjcf']),
            'world_path':str(assets['world']),'world_sha256':sha(assets['world']),
            'map_yaml_path':str(assets['map_yaml']),'map_yaml_sha256':sha(assets['map_yaml']),
            'map_pgm_path':str(assets['map_pgm']),'map_pgm_sha256':sha(assets['map_pgm']),
            'protocol_path':str(out/'protocol_snapshot.json') if protocol.exists() else None,'protocol_sha256':sha(out/'protocol_snapshot.json') if protocol.exists() else None}
    if ledger_path: source.update(evaluation_ledger_path=str(out/'evaluation_ledger_snapshot.json'),evaluation_ledger_sha256=sha(out/'evaluation_ledger_snapshot.json'))
    result={'schema_version':1,'pipeline':'mobile_rgb_acquisition','trial_id':out.name,'scene_id':manifest['scene_id'],
            'split':manifest['split'],'method':args.method,'requested_count':len(ids),'requested_target_ids':ids,
            'subset_smoke':smoke,'status':'running','source':source,
            'runtime':{'started_at_utc':utc(),'image_id':None,'ros_domain_id':None,'code_sha256':{},
                       'execution_parameters':{'goal_timeout_s':args.goal_timeout,'return_timeout_s':args.return_timeout,
                         'mission_timeout_wall_s':args.mission_timeout,'method':args.method,'gui':args.gui,'navigation_attempts':1,
                         'marker_mode':'gui' if args.gui else 'headless','marker_overlay':'static_markers_v1'}},
            'timing':{k:None for k in ['wall_s','sim_s','modeled_operational_s','planning_s','inference_s']},
            'travel_m':None,'return_home':{'attempted':False,'succeeded':None,'reason':None},
            'targets':[{'target_id':t,'navigation_status':'pending','capture_status':'not_captured',
                        'prediction':None,'confidence':None,'reason':'pending','image_path':None,'image_sha256':None,
                        'human_label':None,'human_reason':None,'attempts':[]} for t in ids]}
    save(out/'result.json',result)
    container=None; launcher_error=None; domain_file=None; dynamic_lock=None
    started=time.monotonic()
    try:
        actual=command(['docker','image','inspect','--format','{{.Id}}',IMAGE])
        if sha(NAV)!=NAV_SHA: raise ValueError('released Nav2 configuration SHA mismatch')
        result['runtime']['image_id']=actual
        result['runtime']['assessment_mode']='offline_rgb'
        dynamic_lock=open('/tmp/ufad_final_dynamic.lock','w')
        fcntl.flock(dynamic_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        domain_cursor=Path('/tmp/ufad_final_last_domain')
        last_domain=int(domain_cursor.read_text()) if domain_cursor.exists() else 170
        domains=[170+(last_domain-170+1+i)%10 for i in range(10)]
        for domain in domains:
            candidate=open(f'/tmp/ufad_final_domain_{domain}.lock','w')
            try: fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: candidate.close(); continue
            existing=command(['docker','ps','-q'])
            if existing:
                env=command(['docker','inspect','--format','{{range .Config.Env}}{{println .}}{{end}}',*existing.splitlines()])
                if f'ROS_DOMAIN_ID={domain}' in env.splitlines(): candidate.close(); continue
            domain_file=candidate; break
        else: raise RuntimeError('No free ROS domain')
        domain_cursor.write_text(str(domain))
        result['runtime']['ros_domain_id']=domain
        for k,dest in [('map_yaml','map.yaml'),('map_pgm','map.pgm')]: shutil.copy2(assets[k],out/dest)
        shutil.copy2(args.manifest,out/'inspection_manifest.json'); shutil.copy2(NAV,out/'nav2_used.yaml')
        (out/'map_places.yaml').write_text('places:\n  start:\n    x: 0.0\n    y: 0.0\n    aliases: [home, origin]\n')
        gui_home=out/'gui_home'; (gui_home/'runtime').mkdir(parents=True); (gui_home/'runtime').chmod(0o700)
        source_files=[p for p in assets['mjcf'].parent.iterdir() if p.is_file()]+[Path(args.manifest).resolve(),NAV]
        code_files=[ROOT/'scripts'/f for f in ['ufad_final_run.sh','ufad_final_launcher.py','ufad_final_mission.py','ufad_final_map_preflight.py','ufad_final_container_entry.sh','ufad_final_parameters.py','ufad_final_sensor_preflight.py','ufad_final_rviz_config.py','ufad_scaled_route.py','pre73_goal_capture.py','ufad_scaled_cutaway.py','ufad_scaled_status_markers.py','ufad_scaled_rviz_config.py','ufad_scaled_3d.rviz']]
        code_files += [ROOT/'scripts/ufad_marker_runtime.py']
        snapshot=out/'runtime_source'
        for original in code_files:
            dest=snapshot/original.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(original,dest)
        result['runtime']['code_snapshot_dir']=str(snapshot)
        result['runtime']['code_snapshot_sha256']={str(snapshot/p.relative_to(ROOT)):sha(p) for p in code_files}
        result['runtime']['code_sha256']={str(p):sha(p) for p in code_files}
        (out/'source_hashes.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in source_files+code_files))
        save(out/'provenance.json',{'image_id':actual,'assessment_mode':'offline_rgb','ros_domain_id':domain,
                                  'source':source,'source_hashes_sha256':sha(out/'source_hashes.sha256')})
        save(out/'result.json',result)
        suffix=f'{os.getpid()}-{int(time.time())}'
        container=f'ufad-final-mission-{suffix}'
        display=os.environ.get('DISPLAY',':1')
        docker=['docker','run','-d','--network','host','--shm-size=1g','--name',container,
                '-e',f'ROS_DOMAIN_ID={domain}','-e',f'DISPLAY={display}',
                '-e',f'UFAD_MARKER_MODE={"gui" if args.gui else "headless"}',
                '-v','/tmp/.X11-unix:/tmp/.X11-unix','-v',f'{gui_home}:/tmp/ufad-final-gui',
                '-v',f'{assets["mjcf"].parent}:/scaled_scene:ro','-v',f'{snapshot}/scripts:/work:ro',
                '-v',f'{ROOT}:{ROOT}:ro','-v',f'{out}:/results',IMAGE,
                'bash','/work/ufad_final_container_entry.sh']
        command(docker)
        print(f'Scene={manifest["scene_id"]} method={args.method} targets={len(ids)} ROS domain={domain} output={out}',flush=True)
        execbase=['docker','exec','-u',f'{os.getuid()}:{os.getgid()}','-e',f'ROS_DOMAIN_ID={domain}','-e','PYTHONPATH=/results/runtime_source',container]
        ros='source /microduck_ros2/.ws/install/setup.bash; exec '+PYTHON+' "$@"'
        command(execbase+['bash','-lc',ros,'bash','/work/ufad_final_map_preflight.py','--out','/results/runtime_map_preflight.json'],log=out/'map_preflight.log',timeout=210)
        marker_runtime=json.loads((out/'marker_runtime.json').read_text())
        if marker_runtime['mode'] != ('gui' if args.gui else 'headless'):
            raise ValueError('Marker runtime mode differs from requested GUI mode')
        if sha(out/'runtime_sim_node.py') != marker_runtime['patched_sim_sha256'] or sha(out/'runtime_sim.yaml') != marker_runtime['runtime_config_sha256']:
            raise ValueError('Marker runtime source/config snapshot mismatch')
        result['runtime']['marker_runtime']=marker_runtime
        result['runtime']['marker_runtime_sha256']=sha(out/'marker_runtime.json')
        save(out/'result.json',result)
        command(execbase+['bash','-lc',ros,'bash','/work/ufad_final_parameters.py','--out','/results/runtime_parameters.json'],log=out/'parameters.log',timeout=150)
        command(execbase+['bash','-lc',ros,'bash','/work/ufad_final_sensor_preflight.py','--out','/results/runtime_sensor_preflight.json'],log=out/'sensor_preflight.log',timeout=135)
        if args.gui:
            command([sys.executable,str(snapshot/'scripts/ufad_final_rviz_config.py'),'--map',str(out/'map.yaml'),'--template',str(snapshot/'scripts/ufad_scaled_3d.rviz'),'--out',str(out/'rviz_scaled.rviz')])
            for script,extra_env,logfile in [('ufad_scaled_cutaway.py',['-e',f'PRE77_SCENE={ROBOT}/scene.xml'],'cutaway.log'),('ufad_scaled_status_markers.py',['-e','UFAD_SCALED_RUN_DIR=/results'],'status_markers.log')]:
                command(['docker','exec','-d','-u',f'{os.getuid()}:{os.getgid()}','-e',f'ROS_DOMAIN_ID={domain}',*extra_env,container,'bash','-lc',f'source /microduck_ros2/.ws/install/setup.bash; exec {PYTHON} /work/{script} > /results/{logfile} 2>&1'])
            command(['docker','exec','-d','-u',f'{os.getuid()}:{os.getgid()}','-e',f'ROS_DOMAIN_ID={domain}','-e',f'DISPLAY={display}','-e','QT_X11_NO_MITSHM=1','-e','LIBGL_ALWAYS_SOFTWARE=1','-e','HOME=/tmp/ufad-final-gui','-e','XDG_RUNTIME_DIR=/tmp/ufad-final-gui/runtime','-w','/microduck_ros2',container,'bash','-lc','source .ws/install/setup.bash; exec pixi run -e ci rviz2 -d /results/rviz_scaled.rviz --ros-args -p use_sim_time:=true > /results/rviz.log 2>&1'])
        import yaml
        checker=yaml.safe_load(NAV.read_text())['controller_server']['ros__parameters']['general_goal_checker']
        mission_args=['/work/ufad_final_mission.py','--config','/results/inspection_manifest.json','--out','/results','--scene',manifest['scene_id'],
                      '--appearance','realistic','--scene-xml',ROBOT+'/scene.xml','--metadata','/results/provenance.json','--method',args.method,
                      '--project-root','/results/runtime_source','--xy-tolerance',str(checker['xy_goal_tolerance']),'--yaw-tolerance',str(checker['yaw_goal_tolerance']),
                      '--goal-timeout',str(args.goal_timeout),'--return-timeout',str(args.return_timeout),
                      '--mission-timeout',str(args.mission_timeout),'--max-attempts','1']
        if smoke: mission_args+=['--subset-smoke']
        mission_args+=ids
        result['timing']['startup_wall_s']=time.monotonic()-started
        code=command(execbase+['bash','-lc',ros,'bash',*mission_args],log=out/'mission.log',timeout=args.mission_timeout+args.return_timeout+240,check=False)
        result['runtime']['mission_exit_code']=code
        command(execbase+['bash','-lc',ros,'bash','/work/ufad_final_map_preflight.py','--out','/results/runtime_map_postflight.json','--timeout','15'],log=out/'map_postflight.log',timeout=30)
    except KeyboardInterrupt:
        launcher_error=('termination_signal_'+TERMINATION_SIGNAL) if TERMINATION_SIGNAL else 'interrupted_keyboard_or_signal'
    except Exception as exc:
        launcher_error=f'{type(exc).__name__}: {exc}'
        print(launcher_error,file=sys.stderr,flush=True)
    finally:
        for name,logname in [(container,'nav.log')]:
            if name:
                command(['docker','logs',name],log=out/logname,check=False)
                command(['docker','inspect',name],log=out/(logname+'.inspect.json'),check=False)
                command(['docker','stop','-t','5',name],check=False)
                command(['docker','rm',name],check=False)
        if domain_file: domain_file.close()
        if dynamic_lock: dynamic_lock.close()
        result=canonicalize(out,result,launcher_error)
        snapshots=result['runtime'].get('code_snapshot_sha256',{})
        code_changes=[path for path,digest in snapshots.items() if not Path(path).is_file() or sha(path)!=digest]
        result['runtime']['code_snapshot_unchanged']=not code_changes
        if code_changes:
            result['status']='invalid'; result['reason']='runtime_code_snapshot_changed'
            result['runtime']['changed_snapshot_files']=code_changes
        result['runtime']['finished_at_utc']=utc()
        result['timing']['launcher_wall_s']=time.monotonic()-started
        if launcher_error and (launcher_error.startswith('termination_signal_') or launcher_error=='interrupted_keyboard_or_signal'): result['status']='cancelled'
        save(out/'result.json',result)
        print(json.dumps({'status':result['status'],'mission_outcome':result.get('mission_outcome'),'result':str(out/'result.json'),'captured':sum(r['capture_status']=='captured' for r in result['targets']),'return_home':result['return_home']['succeeded']},ensure_ascii=False),flush=True)
    return 0 if result['status']=='completed' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--count',type=int,choices=[25,50,100])
    p.add_argument('--targets',nargs='+')
    p.add_argument('--method',choices=['B'],default='B')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--goal-timeout',type=int,default=180)
    p.add_argument('--return-timeout',type=int,default=180)
    p.add_argument('--mission-timeout',type=int,default=7200)
    p.add_argument('--gui',action='store_true')
    def interrupted(_signum,_frame):
        global TERMINATION_SIGNAL
        TERMINATION_SIGNAL=signal.Signals(_signum).name
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    a=p.parse_args()
    if bool(a.count)==bool(a.targets): p.error('choose --count or dev-only --targets')
    if min(a.goal_timeout,a.return_timeout,a.mission_timeout)<=0: p.error('timeouts must be positive')
    if a.mission_timeout <= a.return_timeout+15: p.error('mission timeout needs return plus 15s cancellation reserve')
    try: return launch(a)
    except (ValueError,FileNotFoundError,RuntimeError) as exc: print(str(exc),file=sys.stderr); return 2


if __name__=='__main__':
    raise SystemExit(main())
