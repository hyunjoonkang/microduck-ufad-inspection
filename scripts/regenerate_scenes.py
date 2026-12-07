#!/usr/bin/env python3
"""Regenerate the three released scenes in a new directory, preserving frozen inputs."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('I100_bent_04_facilities_01', 'I100_bent_04_facilities_no_cable_01', 'I100_mixed_05_facilities_01')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='New empty project-style output directory')
    a = p.parse_args()
    out = a.out.resolve()
    if out == ROOT or out in ROOT.parents or (out.exists() and any(out.iterdir())):
        p.error('Choose a new empty output directory, not the released repository')
    out.mkdir(parents=True, exist_ok=True)
    files = ['simulation/irregular_ufad/generate.py',
             'simulation/variants/facilities_01/generate.py',
             'simulation/variants/facilities_01/derive_bent_no_cable.py',
             'simulation/reference/scene_apartment.xml',
             'config/variants/bent_facilities_01.json',
             'config/variants/mixed_facilities_01.json']
    for rel in files:
        dest = out/rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/rel, dest)
    shutil.copytree(ROOT/'simulation/scaled_ufad/assets', out/'simulation/scaled_ufad/assets')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for kind, seed in [('bent', 4), ('mixed', 5)]:
        subprocess.run([sys.executable, str(out/'simulation/irregular_ufad/generate.py'),
                        '--scale', '100', '--type', kind, '--seed', str(seed), '--split', 'evaluation'], check=True, cwd=out, env=env)
        subprocess.run([sys.executable, str(out/'simulation/variants/facilities_01/generate.py'),
                        '--spec', f'config/variants/{kind}_facilities_01.json'], check=True, cwd=out, env=env)
    subprocess.run([sys.executable, str(out/'simulation/variants/facilities_01/derive_bent_no_cable.py')], check=True, cwd=out, env=env)
    print(json.dumps({'generated_project': str(out), 'scene_ids': SCENES,
        'note': 'Inspect regenerated manifests before generating matching camera plans; frozen release inputs were not modified.'}))

if __name__ == '__main__':
    main()
