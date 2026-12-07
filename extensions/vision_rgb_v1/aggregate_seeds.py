"""Aggregate all declared seeds on the same locked test set, without selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .dataset import sha256


def aggregate(seed_reports: dict[int, Path], out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    if len(seed_reports) < 2:
        raise ValueError('at least two independent training seeds are required')
    rows=[]
    reference_images=None
    reference_dataset=None
    for seed,path in sorted(seed_reports.items()):
        report=json.loads(path.read_text())
        if report['split']!='test':
            raise ValueError(f'seed {seed} report is not a test report')
        images=[(r['source_image'],r['truth'],r['target_id']) for r in report['rows']]
        if reference_images is None:
            reference_images=images
            reference_dataset=report['dataset_manifest_sha256']
        elif images!=reference_images or report['dataset_manifest_sha256']!=reference_dataset:
            raise ValueError('seeds must use the identical locked test frames and labels')
        counts=report['summary']['counts']
        rows.append({'seed':seed,'report':str(path),'report_sha256':sha256(path),
                     'requested_images':counts['total'],
                     'correct_requested':counts.get('correct',0),
                     'held':sum(v for k,v in counts.items() if k.startswith('hold_')),
                     'wrong_target':counts.get('wrong_target',0),
                     'missing_as_sealed':counts.get('missing_as_sealed',0),
                     'detector_ap50':report['detection']['ap50'],
                     'detector_ap50_95':report['detection']['ap50_95'],
                     'classifier_confidence':report['policy']['classifier_confidence']})
    total=rows[0]['requested_images']
    if any(r['requested_images']!=total for r in rows):
        raise ValueError('different requested denominators')
    correct_rates=[r['correct_requested']/total for r in rows]
    result={'issue':'PRE-106','dataset_manifest_sha256':reference_dataset,
            'same_locked_holdout':True,'test_frames':total,'seeds':rows,
            'mean_correct_requested':statistics.mean(correct_rates),
            'sample_sd_correct_requested':statistics.stdev(correct_rates),
            'interpretation':'This SD measures training-seed variation on one correlated synthetic test set, not independent-scene sampling uncertainty or field accuracy.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed-report',action='append',required=True,
                   help='SEED:PATH to frozen test evaluation.json; specify at least two')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    paths={}
    for item in a.seed_report:
        seed,path=item.split(':',1)
        if int(seed) in paths:
            raise ValueError(f'duplicate seed {seed}')
        paths[int(seed)]=Path(path)
    report=aggregate(paths,a.out)
    print(json.dumps({'seeds':len(report['seeds']),
                      'mean_correct_requested':report['mean_correct_requested'],
                      'sample_sd_correct_requested':report['sample_sd_correct_requested']}))


if __name__=='__main__':
    main()
