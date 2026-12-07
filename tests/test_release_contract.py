"""Checks the public experiment contract without running ROS or a model."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('I100_bent_04_facilities_01', 'I100_bent_04_facilities_no_cable_01',
          'I100_mixed_05_facilities_01')


def load(scene):
    return json.loads((ROOT/'config/variants'/f'{scene}_manifest.json').read_text())


def test_final_scenes_keep_frozen_nested_targets_and_assets():
    for scene in SCENES:
        manifest = load(scene)
        all_ids = {t['id'] for t in manifest['targets']}
        assert len(all_ids) == 100
        selected = [set(manifest['inspection_sets'][str(n)]) for n in (25, 50, 100)]
        assert list(map(len, selected)) == [25, 50, 100]
        assert selected[0] < selected[1] < selected[2] == all_ids
        for path in manifest['assets']['profiles']['realistic'].values():
            assert (ROOT/path).is_file(), path
        assert (ROOT/manifest['assets']['truth']).is_file()
        plan = json.loads((ROOT/'config/cameras'/f'{scene}_camera_plan.json').read_text())
        assert set(plan['target_ids']) == all_ids


def test_no_cable_control_preserves_targets_map_and_other_geometry():
    cable = load(SCENES[0]); no_cable = load(SCENES[1])
    assert cable['targets'] == no_cable['targets']
    assert cable['inspection_sets'] == no_cable['inspection_sets']
    for key in ['map_pgm', 'map_yaml']:
        a = (ROOT/cable['assets']['profiles']['realistic'][key]).read_bytes()
        b = (ROOT/no_cable['assets']['profiles']['realistic'][key]).read_bytes()
        assert a == b
    ca = ET.parse(ROOT/cable['assets']['profiles']['realistic']['world']).getroot()
    nc = ET.parse(ROOT/no_cable['assets']['profiles']['realistic']['world']).getroot()
    geoms_a = {e.attrib['name']: e.attrib for e in ca.iter('geom') if 'name' in e.attrib}
    geoms_b = {e.attrib['name']: e.attrib for e in nc.iter('geom') if 'name' in e.attrib}
    removed = geoms_a.keys() - geoms_b.keys()
    assert len(removed) == 18, removed
    assert all('cable' in name for name in removed)
    assert all(geoms_a[name] == attributes for name, attributes in geoms_b.items())


def test_model_metadata_and_policy_are_pinned():
    model = json.loads((ROOT/'config/vision/model_manifest.json').read_text())
    for key, file_key in [('policy_sha256', 'policy'), ('dataset_manifest_sha256', 'dataset_manifest')]:
        actual = hashlib.sha256((ROOT/model[file_key]).read_bytes()).hexdigest()
        assert actual == model[key]
    for spec in model['weights'].values():
        assert len(spec['sha256']) == 64
        assert spec['path'].startswith('models/')


def test_reproduction_plan_has_21_acquisitions_and_no_fixed_repeats():
    import importlib.util
    spec = importlib.util.spec_from_file_location('release_reproduce', ROOT/'scripts/reproduce.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cmds = list(module.commands('acquire'))
    assert len(cmds) == 21
    fixed = [cmd for cmd in cmds if '--arm' in cmd]
    assert len(fixed) == 12
    assert all(cmd[cmd.index('--count') + 1] == '100' for cmd in fixed)
    assert len(list(module.commands('analyze'))) == 42
