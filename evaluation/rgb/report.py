"""Build the 45-condition table from RGB replay plus offline identity audits."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from extensions.vision_rgb_v1.dataset import sha256
from .replay import validate_source

ROOT = Path(__file__).resolve().parents[2]
SCENES = {
    'I100_bent_04_facilities_no_cable_01': 'bent_no_cable',
    'I100_bent_04_facilities_01': 'bent_cable',
    'I100_mixed_05_facilities_01': 'mixed_cable',
}
METHODS = ('A0', 'A1', 'A2', 'A4', 'B')
OUTCOMES = ('correct', 'hold', 'wrong_target', 'unmatched_box', 'wrong_state', 'not_captured')


def classify_outcome(record, identity, truth):
    if record['capture_status'] != 'captured':
        return 'not_captured'
    assessment = record['assessment']
    if not assessment:
        raise ValueError('captured RGB has no inference decision')
    if assessment['status'] == 'hold':
        return 'hold'
    if identity == 'other_target':
        return 'wrong_target'
    if identity != 'requested_target':
        return 'unmatched_box'
    return 'correct' if assessment['prediction'] == truth else 'wrong_state'


def score_condition(target_ids, records, identities, truth):
    counts = Counter({name: 0 for name in OUTCOMES})
    missing_correct = truth_missing = missing_as_sealed = 0
    details = []
    for tid in target_ids:
        if tid not in records or tid not in identities or tid not in truth:
            raise ValueError(f'missing inference, identity, or truth record: {tid}')
        record = records[tid]
        state = truth[tid]['state']
        identity = identities[tid]['selected_identity']
        outcome = classify_outcome(record, identity, state)
        counts[outcome] += 1
        truth_missing += int(state == 'missing')
        missing_correct += int(state == 'missing' and outcome == 'correct')
        missing_as_sealed += int(state == 'missing' and outcome == 'wrong_state'
                                 and record['assessment']['prediction'] == 'sealed')
        details.append({'target_id': tid, 'truth': state, 'outcome': outcome,
                        'identity': identity})
    n = len(target_ids)
    assert sum(counts.values()) == n
    return {'n': n, 'captured': n - counts['not_captured'], **dict(counts),
            'truth_missing': truth_missing, 'missing_correct': missing_correct,
            'missing_as_sealed': missing_as_sealed,
            'correct_fraction_all_targets': counts['correct'] / n if n else None,
            'details': details}


def timeout_attempts(source):
    """Elapsed time of failed attempts includes motion and recovery, not just waiting."""
    target_s = []
    for target in source['targets']:
        for attempt in target.get('raw_navigation_attempts', []):
            if attempt.get('status') in ('timeout', 'timed_out'):
                target_s.append(attempt.get('wall_elapsed_s', 0.))
    home = source.get('return_home', {})
    raw = home.get('raw') or {}
    return_s = raw.get('wall_elapsed_s', 0.) if raw.get('status') in ('timeout', 'timed_out') else 0.
    return {'target_timeout_attempts': len(target_s),
            'target_timeout_wall_s': sum(target_s),
            'return_timeout_attempts': int(return_s > 0), 'return_timeout_wall_s': return_s}


def build(index_path: Path, out: Path, *, allow_incomplete=False, root: Path = ROOT):
    if out.exists():
        raise FileExistsError(out)
    index = json.loads(index_path.read_text())
    rows = []
    policy_identity = None
    input_provenance = []
    for entry in index['acquisitions']:
        paths = {key: (root / entry[key]).resolve() for key in ('result', 'replay', 'identity', 'manifest', 'truth')}
        data = {key: json.loads(path.read_text()) for key, path in paths.items()}
        source, replay, audit = data['result'], data['replay'], data['identity']
        ids, _ = validate_source(source)
        scene = source['scene_id']
        method = source['method']
        if scene not in SCENES or method not in METHODS:
            raise ValueError('acquisition outside the final experiment scope')
        if any(data[key]['scene_id'] != scene for key in ('replay', 'identity', 'manifest', 'truth')):
            raise ValueError('mixed scene provenance')
        if replay['source_result_sha256'] != sha256(paths['result']):
            raise ValueError('stale replay source')
        if audit['source_result_sha256'] != sha256(paths['result']) or audit['replay_sha256'] != sha256(paths['replay']):
            raise ValueError('stale target-identity audit')
        if audit['manifest_sha256'] != sha256(paths['manifest']):
            raise ValueError('audit scene manifest changed')
        this_policy = (replay['detector_sha256'], replay['classifier_sha256'],
                       json.dumps(replay['policy'], sort_keys=True))
        if policy_identity is not None and this_policy != policy_identity:
            raise ValueError('A/B comparison requires identical weights and frozen policy')
        policy_identity = this_policy
        records = {r['requested_target_id']: r for r in replay['records']}
        identities = {r['target_id']: r for r in audit['rows']}
        if len(records) != len(replay['records']) or len(identities) != len(audit['rows']):
            raise ValueError('duplicate target in replay or identity audit')
        if set(records) != set(ids) or set(identities) != set(ids):
            raise ValueError('acquisition/replay/audit target set mismatch')
        counts = (source['requested_count'],) if method == 'B' else (25, 50, 100)
        if method != 'B' and source['requested_count'] != 100:
            raise ValueError('fixed-camera table must subset one N100 acquisition')
        for n in counts:
            if n not in (25, 50, 100):
                raise ValueError('final experiment target count must be 25, 50, or 100')
            target_ids = data['manifest']['inspection_sets'][str(n)]
            if method == 'B' and set(target_ids) != set(ids):
                raise ValueError('B target list differs from the frozen subset')
            result = score_condition(target_ids, records, identities, data['truth']['targets'])
            row = {'scene': SCENES[scene], 'method': method, **result,
                   'acquisition': entry['result'], 'replay': entry['replay']}
            if method == 'B':
                row.update(wall_s=source.get('timing', {}).get('wall_s'),
                           sim_s=source.get('timing', {}).get('sim_s'),
                           travel_m=source.get('travel_m'),
                           return_home=source.get('return_home', {}).get('succeeded'),
                           mission_outcome=source.get('mission_outcome'), **timeout_attempts(source))
            rows.append(row)
        input_provenance.append({key: {'path': entry[key], 'sha256': sha256(path)}
                                 for key, path in paths.items()})
    expected = {(scene, n, method) for scene in SCENES.values() for n in (25, 50, 100) for method in METHODS}
    keys = [(r['scene'], r['n'], r['method']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate condition; do not pool repeated runs implicitly')
    missing = expected - set(keys)
    if missing and not allow_incomplete:
        raise ValueError(f'{len(missing)} of 45 conditions absent; use --allow-incomplete only for explicit partial validation')
    rows.sort(key=lambda r: (list(SCENES.values()).index(r['scene']), r['n'], METHODS.index(r['method'])))
    mobile = [r for r in rows if r['method'] == 'B']
    aggregate_fields = ('n', 'captured', *OUTCOMES)
    report = {'schema_version': 1, 'scope': 'one declared run per B condition; fixed N100 subsets',
              'complete_45_conditions': not missing, 'missing_conditions': sorted(missing),
              'inference': 'full RGB -> predicted bbox -> padded crop -> state or hold',
              'identity': 'post-hoc saved-state MuJoCo plate segmentation, IoU >= 0.5',
              'mobile_totals': {key: sum(r[key] for r in mobile) for key in aggregate_fields},
              'note': 'Totals count inspection opportunities across nested subsets, not distinct physical fittings.',
              'inputs': input_provenance, 'rows': rows}
    out.mkdir(parents=True)
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ['scene', 'n', 'method', 'captured', *OUTCOMES, 'truth_missing', 'missing_correct',
              'missing_as_sealed', 'correct_fraction_all_targets', 'wall_s', 'sim_s', 'travel_m',
              'return_home', 'target_timeout_attempts', 'target_timeout_wall_s',
              'return_timeout_attempts', 'return_timeout_wall_s']
    with (out / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT, help='base for relative index paths')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    report = build(args.index, args.out, allow_incomplete=args.allow_incomplete, root=args.root)
    print(json.dumps({'complete': report['complete_45_conditions'], 'conditions': len(report['rows']),
                      'mobile_totals': report['mobile_totals']}))


if __name__ == '__main__':
    main()
