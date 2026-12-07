#!/usr/bin/env python3
"""Verify or install the frozen detector/classifier without committing model bytes."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT/'config/vision/model_manifest.json')
    p.add_argument('--from-dir', type=Path, help='Directory containing detector.pt and classifier.pt')
    args = p.parse_args()
    spec = json.loads(args.manifest.read_text())
    for label, meta in spec['weights'].items():
        target = (ROOT/meta['path']).resolve()
        if not target.is_relative_to(ROOT/'models'):
            p.error('Model target must be inside the ignored models/ directory')
        source = args.from_dir/f'{label}.pt' if args.from_dir else target
        if not source.is_file():
            p.error(f'Missing {source}. Supply the frozen model assets using --from-dir.')
        if checksum(source) != meta['sha256']:
            p.error(f'{label}: SHA256 mismatch; this is not the frozen presentation model')
        if args.from_dir and source.resolve() != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                staging = Path(tmp.name)
            try:
                shutil.copyfile(source, staging)
                staging.replace(target)
            finally:
                staging.unlink(missing_ok=True)
        print(f'{label}: verified {meta["path"]}')


if __name__ == '__main__':
    main()
