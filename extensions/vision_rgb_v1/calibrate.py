"""Select classifier hold threshold from validation only; freeze before test."""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .dataset import sha256
from .evaluate import summarize
from .pipeline import Policy


THRESHOLDS=(.50,.60,.70,.80,.90,.95)


def calibrate(validation: Path, out: Path) -> dict:
    if out.exists(): raise FileExistsError(out)
    report=json.loads(validation.read_text())
    if report['split']!='val': raise ValueError('policy selection may read validation only')
    base=Policy(**report['policy'])
    candidates=[]
    for threshold in THRESHOLDS:
        rows=deepcopy(report['rows'])
        for row in rows:
            decision=row['v2']; probs=decision.get('probabilities')
            if decision['selected_index'] is None or not probs or decision['reason'] not in (None,'low_class_confidence'):
                continue
            label=max(probs,key=probs.get)
            if probs[label]>=threshold:
                decision.update(status='assessed',reason=None,prediction=label,confidence=probs[label])
            else:
                decision.update(status='hold',reason='low_class_confidence',prediction=None,confidence=probs[label])
        summary=summarize(rows)
        counts=summary['counts']
        candidates.append({'threshold':threshold,'summary':summary,
                           'constraint_met':counts.get('missing_as_sealed',0)==0,
                           'correct_requested':counts.get('correct',0)})
    eligible=[c for c in candidates if c['constraint_met']]
    ranked=eligible if eligible else candidates
    # Prefer more correct requested targets, then more coverage; a tie keeps
    # the higher confidence threshold to avoid gratuitous low-confidence calls.
    chosen=max(ranked,key=lambda c:(c['correct_requested'],c['summary']['coverage_requested'] or 0,c['threshold']))
    policy={**asdict(base),'classifier_confidence':chosen['threshold']}
    out.mkdir(parents=True)
    (out/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    result={'issue':'PRE-106','selected_from':'validation_only','validation_report':str(validation),
            'validation_report_sha256':sha256(validation),'threshold_candidates':candidates,
            'selected_classifier_confidence':chosen['threshold'],
            'missing_as_sealed_zero_constraint_met':chosen['constraint_met'],
            'policy_path':'policy.json'}
    (out/'calibration.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(calibrate(a.validation,a.out)))


if __name__=='__main__':main()
