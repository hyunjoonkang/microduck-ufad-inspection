"""Evaluate frozen PRE-106 weights on every holdout RGB, including holds."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from .dataset import audit_manifest, sha256
from .pipeline import Candidate, Policy, UltralyticsClassifier, UltralyticsDetector, assess_rgb, load_policy


def iou(a, b) -> float:
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3])
    intersection=max(0,x1-x0)*max(0,y1-y0)
    area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    return intersection/(area_a+area_b-intersection) if area_a+area_b-intersection else 0.0


def summarize(rows: list[dict]) -> dict:
    counts=Counter()
    matrix={truth:{outcome:0 for outcome in ('sealed','missing','hold','wrong_target')}
            for truth in ('sealed','missing')}
    for row in rows:
        truth=row['truth']; result=row['v2']; prediction=result['prediction']
        counts['total']+=1;counts['truth_'+truth]+=1
        if result['status']=='assessed':
            counts['assessed']+=1
            counts['correct']+=int(prediction==truth and row['selected_identity']=='requested_target')
            counts[f'{truth}_as_{prediction}']+=1
            if row['selected_identity']=='requested_target':
                counts[f'{truth}_as_{prediction}_correct_target']+=1
                matrix[truth][prediction]+=1
            else: matrix[truth]['wrong_target']+=1
        else:
            counts['hold_'+result['reason']]+=1
            matrix[truth]['hold']+=1
        counts['wrong_target']+=int(row['selected_identity']=='other_target')
        counts['selected_target_iou50']+=int(row['selected_identity']=='requested_target')
    total=counts['total']; assessed=counts['assessed']; missing=counts['truth_missing']
    tp=counts['missing_as_missing_correct_target']
    predicted_missing=counts['missing_as_missing']+counts['sealed_as_missing']
    precision=tp/predicted_missing if predicted_missing else None
    recall=tp/missing if missing else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None
    return {'counts':dict(counts),'confusion_requested':matrix,
            'coverage_requested':assessed/total if total else None,
            'accuracy_assessed':counts['correct']/assessed if assessed else None,
            'missing_as_sealed_per_requested_missing':counts['missing_as_sealed']/missing if missing else None,
            'missing_precision_per_predicted_missing':precision,
            'missing_recall_per_requested_missing':recall,
            'missing_f1':f1}


def detection_counts(rows: list[dict]) -> dict:
    tp=fp=fn=0
    for row in rows:
        ground=list(row['all_visible_boxes'].values())
        detected=sorted(row['v2']['candidates'],key=lambda c:c['confidence'],reverse=True)
        unmatched=set(range(len(ground)))
        for candidate in detected:
            best=max(unmatched,key=lambda i:iou(candidate['xyxy'],ground[i])) if unmatched else None
            if best is not None and iou(candidate['xyxy'],ground[best])>=.5:
                unmatched.remove(best);tp+=1
            else: fp+=1
        fn+=len(unmatched)
    return {'tp_iou50':tp,'fp_iou50':fp,'fn_iou50':fn,'fp_per_image':fp/len(rows) if rows else None,
            'recall_iou50':tp/(tp+fn) if tp+fn else None}


def evaluate(dataset: Path, detector_weights: Path, classifier_weights: Path, out: Path,
             *, split: str='test', policy: Policy=Policy()) -> dict:
    out=out.resolve()
    if out.exists(): raise FileExistsError(out)
    dataset=dataset.resolve()
    manifest=json.loads((dataset/'manifest.json').read_text())
    audit_manifest(manifest['rows'],manifest['group_split'])
    if split not in ('val','test'): raise ValueError('only val or test evaluation')
    rows=[r for r in manifest['rows'] if r['split']==split]
    if not rows: raise ValueError(f'empty {split}')
    detector=UltralyticsDetector(detector_weights)
    classifier=UltralyticsClassifier(classifier_weights)
    out.mkdir(parents=True)
    details=[]
    for source in rows:
        image=Image.open(dataset/source['image'])
        v2,crop=assess_rgb(image,detector,classifier,policy)
        selected='none'
        i=v2['selected_index']
        if i is not None:
            box=v2['candidates'][i]['xyxy']
            similarities={tid:iou(box,gt) for tid,gt in source['all_visible_boxes'].items()}
            winner=max(similarities,key=similarities.get) if similarities else None
            if winner and similarities[winner]>=.5:
                selected='requested_target' if winner==source['target_id'] else 'other_target'
            else: selected='unmatched_box'
        if crop is not None:
            crop_path=out/f'{Path(source["image"]).stem}_classifier_input.png'
            crop.save(crop_path)
        details.append({'source_image':source['image'],'truth':source['state'],
                        'target_id':source['target_id'],'scene_id':source['scene_id'],
                        'view':source['view'], 'target_visible':source['target_visible'],
                        'all_visible_boxes':source['all_visible_boxes'],
                        'selected_identity':selected,'v2':v2})
    validation=detector.model.val(data=str(dataset/'detection'/'dataset.yaml'),split=split,
        imgsz=640,project=str(out),name='detector_validation',exist_ok=False,verbose=False)
    ap={'ap50':float(validation.box.map50),'ap50_95':float(validation.box.map)}
    report={'schema_version':1,'issue':'PRE-106','split':split,'dataset_manifest_sha256':sha256(dataset/'manifest.json'),
            'detector_sha256':sha256(detector_weights),'classifier_sha256':sha256(classifier_weights),
            'policy':policy.__dict__,'rows':details,'summary':summarize(details),
            'summary_by_scene':{scene:summarize([r for r in details if r['scene_id']==scene])
                                for scene in sorted({r['scene_id'] for r in details})},
            'summary_by_view':{view:summarize([r for r in details if r['view']==view])
                               for view in sorted({r['view'] for r in details})},
            'detection':{**ap,**detection_counts(details)},
            'detection_by_scene':{scene:detection_counts([r for r in details if r['scene_id']==scene])
                                  for scene in sorted({r['scene_id'] for r in details})},
            'note':'Synthetic same-asset-family holdout; GT boxes are used only for offline identity/detector evaluation, never inference.'}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--detector',type=Path,required=True)
    p.add_argument('--classifier',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--policy-json',type=Path)
    a=p.parse_args()
    result=evaluate(a.dataset,a.detector,a.classifier,a.out,split=a.split,policy=load_policy(a.policy_json))
    print(json.dumps(result['summary']))


if __name__=='__main__': main()
