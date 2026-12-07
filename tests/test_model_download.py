"""Ensure public model installation rejects corrupt archives and unsafe members."""
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
spec = importlib.util.spec_from_file_location('download_models', ROOT/'scripts/download_models.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_archive_must_match_published_checksum(tmp_path):
    bundle = tmp_path/'bundle.tar.gz';bundle.write_bytes(b'changed')
    with pytest.raises(ValueError, match='mismatch'):
        module.validate_archive(bundle, {'size_bytes':7, 'sha256':hashlib.sha256(b'correct').hexdigest()})


def test_only_expected_models_are_written(tmp_path):
    bundle=tmp_path/'bundle.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        for name in ('detector.pt','classifier.pt','../../escape'):
            info=tarfile.TarInfo(name);info.size=4;archive.addfile(info,io.BytesIO(b'data'))
    out=tmp_path/'out';out.mkdir()
    module.extract_weights(bundle,out)
    assert sorted(p.name for p in out.iterdir()) == ['classifier.pt','detector.pt']


def test_symlink_model_is_rejected(tmp_path):
    bundle=tmp_path/'bundle.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        info=tarfile.TarInfo('detector.pt');info.type=tarfile.SYMTYPE;info.linkname='/etc/passwd';archive.addfile(info)
    with pytest.raises(ValueError, match='regular'):
        module.extract_weights(bundle,tmp_path)
