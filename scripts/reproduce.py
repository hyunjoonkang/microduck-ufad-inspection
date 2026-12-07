#!/usr/bin/env python3
"""Print or sequentially execute the final acquisition -> RGB -> audit -> report workflow."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def commands(stage, scene=None, method=None, count=None):
    index = json.loads((ROOT/'config/evaluation/example_index.json').read_text())
    matrix = json.loads((ROOT/'config/evaluation/final_matrix.json').read_text())
    scene_names = {v: k for k, v in matrix['scene_ids'].items()}
    for entry in index['acquisitions']:
        scene_id = Path(entry['manifest']).stem.removesuffix('_manifest')
        arm_count = Path(entry['result']).parent.name
        arm, n_text = arm_count.split('_N')
        n = int(n_text)
        if scene and scene_names[scene_id] != scene:
            continue
        if method and arm != method:
            continue
        if count and n != count:
            continue
        out = str(Path(entry['result']).parent)
        if stage == 'acquire':
            base = ['bash', 'scripts/ufad_final_run.sh' if arm == 'B' else 'scripts/ufad_final_camera.sh',
                    '--manifest', entry['manifest'], '--count', str(n), '--out', out]
            if arm == 'B':
                base += ['--method', 'B']
            else:
                base += ['--camera-plan', f'config/cameras/{scene_id}_camera_plan.json', '--arm', arm]
            yield base
        elif stage == 'analyze':
            yield ['bash', 'scripts/vision.sh', 'evaluation.rgb.replay', '--result', entry['result'],
                   '--detector', 'models/rgb_seed106/detector.pt',
                   '--classifier', 'models/rgb_seed106/classifier.pt',
                   '--policy-json', 'config/vision/policy_seed106.json',
                   '--image-root', out + '/images',
                   '--out', str(Path(entry['replay']).parent)]
            yield ['bash', 'scripts/audit_rgb.sh', '--result', entry['result'], '--replay', entry['replay'],
                   '--manifest', entry['manifest'], '--out', entry['identity']]
    if stage == 'report':
        yield [sys.executable, '-m', 'evaluation.rgb.report', '--index', 'config/evaluation/example_index.json',
               '--out', 'runs/final/report']
        yield ['bash', 'scripts/vision.sh', 'evaluation.rgb.plot', '--results', 'runs/final/report/results.json',
               '--out', 'runs/final/report/figures']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['acquire','analyze','report','all'], default='all')
    p.add_argument('--scene', choices=['bent_no_cable','bent_cable','mixed_cable'])
    p.add_argument('--method', choices=['A0','A1','A2','A4','B'])
    p.add_argument('--count', type=int, choices=[25,50,100])
    p.add_argument('--execute', action='store_true', help='Run commands; otherwise only print the plan')
    args = p.parse_args()
    if args.stage in ('all', 'report') and (args.scene or args.method or args.count):
        p.error('Use acquire/analyze for a filtered run. The final report requires all 45 conditions.')
    if args.method and args.method != 'B' and args.count and args.count != 100:
        p.error('Fixed arms acquire N100 once; evaluation subsets N25/N50.')
    stages = ['acquire','analyze','report'] if args.stage == 'all' else [args.stage]
    batch = [cmd for stage in stages for cmd in commands(stage, args.scene, args.method, args.count)]
    print(f'{"Executing" if args.execute else "Dry run"}: {len(batch)} commands, sequential execution.', flush=True)
    for cmd in batch:
        print(shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
