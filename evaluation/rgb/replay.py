"""Apply the frozen RGB pipeline to saved A/B photographs, without scene truth."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from PIL import Image

from extensions.vision_rgb_v1.dataset import sha256
from extensions.vision_rgb_v1.pipeline import (
    Policy, UltralyticsClassifier, UltralyticsDetector, assess_rgb, load_policy,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = ROOT / 'config/vision/policy_seed106.json'


def resolve_image(value: str, result_path: Path, image_root: Path | None = None) -> Path:
    """An explicit image root relocates archived runs; never guess another run."""
    path = Path(value)
    if image_root is not None:
        # Acquisition images are unique per target in an A/B run.
        return image_root / path.name
    return path if path.is_absolute() else result_path.parent / path


def validate_source(source: dict) -> tuple[list[str], dict[str, dict]]:
    if source.get('status') in ('running', 'pending', 'initializing', 'not_started', 'started'):
        raise ValueError('acquisition is unfinished; wait for a terminal result')
    ids = source['requested_target_ids']
    if len(ids) != source['requested_count'] or len(set(ids)) != len(ids):
        raise ValueError('invalid inspection target list')
    rows = source['targets']
    by_id = {row['target_id']: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(ids):
        raise ValueError('target records must contain every inspection target exactly once')
    return ids, by_id


def replay(result_path: Path, detector_weights: Path, classifier_weights: Path,
           out: Path, policy: Policy, *, image_root: Path | None = None,
           detector=None, classifier=None) -> dict:
    result_path = result_path.resolve()
    source = json.loads(result_path.read_text())
    ids, source_rows = validate_source(source)
    if out.exists():
        raise FileExistsError(out)
    # Validate captured-file availability before any inference or output writes.
    paths = {}
    for target_id in ids:
        row = source_rows.get(target_id, {})
        if row.get('image_path'):
            path = resolve_image(row['image_path'], result_path, image_root)
            if not path.is_file():
                raise FileNotFoundError(f'captured image missing for {target_id}: {path}')
            digest = sha256(path)
            if row.get('image_sha256') and row['image_sha256'] != digest:
                raise ValueError(f'image SHA changed: {target_id}')
            paths[target_id] = (path, digest)
        elif row.get('capture_status') == 'captured':
            raise ValueError(f'captured record has no image path: {target_id}')
    detector = detector or UltralyticsDetector(detector_weights)
    classifier = classifier or UltralyticsClassifier(classifier_weights)
    out.mkdir(parents=True)
    records = []
    for target_id in ids:
        record = {'requested_target_id': target_id, 'capture_status': 'not_captured',
                  'image_path': None, 'image_sha256': None, 'assessment': None}
        if target_id in paths:
            path, digest = paths[target_id]
            # Only pixels and frozen adapters/policy enter the decision function.
            with Image.open(path) as frame:
                assessment, crop = assess_rgb(frame, detector, classifier, policy)
            record.update(capture_status='captured', image_path=str(path.resolve()),
                          image_sha256=digest, assessment=assessment)
            if crop is not None:
                crop.save(out / f'{target_id}_classifier_input.png')
        records.append(record)
    counts = Counter(total_targets=len(ids))
    for row in records:
        counts['captured'] += int(row['capture_status'] == 'captured')
        assessment = row['assessment']
        if assessment:
            counts['assessed'] += int(assessment['status'] == 'assessed')
            if assessment['status'] == 'hold':
                counts['hold'] += 1
                counts['hold_' + assessment['reason']] += 1
    counts['not_captured'] = len(ids) - counts['captured']
    report = {'schema_version': 1, 'scene_id': source['scene_id'],
              'method': source.get('method'), 'source_run': str(result_path),
              'source_result_sha256': sha256(result_path),
              'detector_sha256': sha256(detector_weights),
              'classifier_sha256': sha256(classifier_weights), 'policy': asdict(policy),
              'usage': 'post-hoc RGB analysis; target identity evaluated separately',
              'summary': dict(counts), 'records': records}
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--detector', type=Path, required=True)
    parser.add_argument('--classifier', type=Path, required=True)
    parser.add_argument('--policy-json', type=Path, default=DEFAULT_POLICY)
    parser.add_argument('--image-root', type=Path, help='directory containing relocated PNGs')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.result, args.detector, args.classifier, args.out,
                    load_policy(args.policy_json), image_root=args.image_root)
    print(json.dumps(result['summary']))


if __name__ == '__main__':
    main()
