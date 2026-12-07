#!/usr/bin/env python3
"""Download the versioned model bundle, verify it, and install frozen weights."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import Request, urlopen

from model_assets import checksum

ROOT = Path(__file__).resolve().parents[1]


def validate_archive(path: Path, asset: dict) -> None:
    if path.stat().st_size != asset['size_bytes'] or checksum(path) != asset['sha256']:
        raise ValueError('Model archive size/SHA256 mismatch; refusing to install')


def extract_weights(path: Path, destination: Path) -> None:
    # Read just the two known plain-file members; never extract paths from a tar.
    with tarfile.open(path, 'r:gz') as archive:
        for name in ('detector.pt', 'classifier.pt'):
            members = [m for m in archive.getmembers() if m.name == name]
            if len(members) != 1 or not members[0].isfile() or members[0].size > 32 * 1024**2:
                raise ValueError(f'Expected one regular bounded model file: {name}')
            with archive.extractfile(members[0]) as source, (destination/name).open('wb') as target:
                shutil.copyfileobj(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Verify/install an already downloaded archive')
    args = parser.parse_args()
    assets = json.loads((ROOT/'config/release_assets.json').read_text())
    asset = next(a for a in assets['assets'] if a['name'] == 'ufad-rgb-seed106-models.tar.gz')
    with tempfile.TemporaryDirectory(prefix='ufad-models-') as folder:
        temp = Path(folder)
        bundle = args.bundle or temp/asset['name']
        if args.bundle is None:
            print(f'Downloading {asset["url"]}', flush=True)
            request = Request(asset['url'], headers={'User-Agent': 'microduck-ufad-inspection/1.0.0'})
            with urlopen(request, timeout=60) as response, bundle.open('wb') as target:
                shutil.copyfileobj(response, target)
        validate_archive(bundle, asset)
        extract_weights(bundle, temp)
        subprocess.run([sys.executable, str(ROOT/'scripts/model_assets.py'), '--from-dir', str(temp)], check=True)
    print('Frozen v1.0.0 models are ready.')


if __name__ == '__main__':
    main()
