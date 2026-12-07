from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image

from .dataset import audit_manifest, group_for_target, prune_exact_duplicate_frames, set_world_state, split_groups
from .evaluate import detection_counts, summarize
from .calibrate import calibrate
from .pipeline import Candidate, Policy, assess_rgb
from .aggregate_seeds import aggregate


class FakeDetector:
    def __init__(self, boxes): self.boxes=boxes
    def detect(self, image): return self.boxes


class FakeClassifier:
    def classify(self, image):
        assert image.size == (224,224)
        return {'sealed':.01,'missing':.99}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.image=Image.new('RGB',(640,360),(100,100,100))
        self.good=Candidate((290,150,350,210),.9)

    def test_metadata_deleted_or_poisoned_is_irrelevant(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'frame.png';self.image.save(p)
            side=Path(d)/'frame.json'
            side.write_text(json.dumps({'qpos':[0,0,0], 'truth':'sealed', 'camera_pose':[0,0,0]}))
            first,_=assess_rgb(Image.open(p),FakeDetector([self.good]),FakeClassifier())
            side.write_text(json.dumps({'qpos':[999,999,999], 'truth':'missing', 'camera_pose':[-42,8]}))
            second,_=assess_rgb(Image.open(p),FakeDetector([self.good]),FakeClassifier())
            side.unlink()
            third,_=assess_rgb(Image.open(p),FakeDetector([self.good]),FakeClassifier())
            for row in (first,second,third): row.pop('latency_s')
            self.assertEqual(first,second);self.assertEqual(second,third)
            self.assertEqual(first['prediction'],'missing')

    def test_zero_detection_is_hold_not_missing(self):
        out,crop=assess_rgb(self.image,FakeDetector([]),FakeClassifier())
        self.assertEqual((out['reason'],out['prediction'],crop),('no_detection',None,None))

    def test_two_central_targets_hold(self):
        out,_=assess_rgb(self.image,FakeDetector([self.good,Candidate((295,155,355,215),.9)]),FakeClassifier())
        self.assertEqual(out['reason'],'ambiguous_target')

    def test_only_central_target_selected(self):
        out,_=assess_rgb(self.image,FakeDetector([Candidate((0,0,30,30),.99),self.good]),FakeClassifier())
        self.assertEqual(out['selected_index'],1)


class DatasetTests(unittest.TestCase):
    def test_cable_variant_same_physical_group(self):
        root=Path(__file__).resolve().parents[2]
        a=json.loads((root/'config/variants/I100_bent_04_facilities_01_manifest.json').read_text())
        b=json.loads((root/'config/variants/I100_bent_04_facilities_no_cable_01_manifest.json').read_text())
        aa={t['id']:group_for_target(a,t) for t in a['targets']}
        bb={t['id']:group_for_target(b,t) for t in b['targets']}
        self.assertEqual(aa,bb)

    def test_split_leakage_rejected(self):
        splits=split_groups({f'g{i}' for i in range(10)})
        one=next(g for g,s in splits.items() if s=='train')
        two=next(g for g,s in splits.items() if s=='test')
        with self.assertRaisesRegex(ValueError,'cross-partition'):
            audit_manifest([{'split':'train','visible_groups':[one,two], 'image_sha256':'a','image':'x'}],splits)
        with self.assertRaisesRegex(ValueError,'leaked'):
            audit_manifest([{'split':'train','visible_groups':[one],'image_sha256':'a','image':'x'},
                            {'split':'test','visible_groups':[two],'image_sha256':'a','image':'y'}],splits)
        report=audit_manifest([{'split':'train','visible_groups':[one],'image_sha256':'a',
                                'perceptual_hash':'0000000000000000','image':'x'},
                               {'split':'test','visible_groups':[two],'image_sha256':'b',
                                'perceptual_hash':'0000000000000001','image':'y'}],splits)
        self.assertEqual(report['near_duplicate_pairs_across_split'],1)

    def test_offline_state_variants(self):
        xml='''<mujoco><worldbody><geom name="P001_plate"/><geom name="P001_conduit" pos="0 0 0" quat="1 0 0 0"/><geom name="P001_continuous_seal" mesh="continuous_seal" pos="0.0015 0 0" quat="1 0 0 0"/><geom name="P002_plate"/><geom name="P002_conduit" pos="1 0 0" quat="1 0 0 0"/></worldbody></mujoco>'''
        manifest={'targets':[{'id':'P001','host_normal_map_xy':[1,0]},
                             {'id':'P002','host_normal_map_xy':[1,0]}]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'world.xml';path.write_text(xml)
            set_world_state(path,manifest,'sealed')
            self.assertIn('P002_continuous_seal',path.read_text())
            set_world_state(path,manifest,'missing')
            self.assertNotIn('continuous_seal"',path.read_text())

    def test_exact_repeated_wall_frame_pruned_before_split_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for split,name in [('train','x'),('val','y')]:
                img=root/'detection/images'/split/f'{name}.png'
                label=root/'detection/labels'/split/f'{name}.txt'
                img.parent.mkdir(parents=True);label.parent.mkdir(parents=True)
                img.write_bytes(b'same rgb');label.write_text('0 .5 .5 .1 .1\n')
                rows.append({'image':str(img.relative_to(root)),'image_sha256':'samehash',
                             'classification_crop':None,'split':split})
            kept,report=prune_exact_duplicate_frames(rows,root)
            self.assertEqual((len(kept),report['removed_cross_split']),(1,1))
            self.assertFalse((root/rows[1]['image']).exists())


class EvaluationTests(unittest.TestCase):
    def test_wrong_target_is_not_correct_even_when_state_matches(self):
        rows=[{'truth':'missing','selected_identity':'other_target','v2':{
            'status':'assessed','prediction':'missing','reason':None,'candidates':[{'xyxy':[0,0,10,10], 'confidence':.8}]},
            'all_visible_boxes':{'P001':[30,30,40,40],'P002':[0,0,10,10]}}]
        summary=summarize(rows)
        self.assertEqual(summary['counts']['correct'],0)
        self.assertEqual(summary['missing_recall_per_requested_missing'],0)
        counts=detection_counts(rows)
        self.assertEqual((counts['tp_iou50'],counts['fn_iou50']),(1,1))

    def test_calibration_rejects_test_and_favors_zero_missing_as_sealed(self):
        from .pipeline import Policy
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'report.json';out=Path(d)/'policy'
            row={'truth':'missing','selected_identity':'requested_target','v2':{
                'selected_index':0,'status':'assessed','reason':None,'prediction':'sealed',
                'confidence':.71,'probabilities':{'sealed':.71,'missing':.29}}}
            src.write_text(json.dumps({'split':'test','policy':Policy().__dict__,'rows':[row]}))
            with self.assertRaisesRegex(ValueError,'validation only'): calibrate(src,out)
            src.write_text(json.dumps({'split':'val','policy':Policy().__dict__,'rows':[row]}))
            result=calibrate(src,out)
            self.assertGreater(result['selected_classifier_confidence'],.71)

    def test_seed_aggregation_requires_identical_locked_frames(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);paths={}
            for seed,target in [(1,'P001'),(2,'P002')]:
                path=root/f'{seed}.json';paths[seed]=path
                path.write_text(json.dumps({'split':'test','dataset_manifest_sha256':'sha',
                    'rows':[{'source_image':'a.png','truth':'sealed','target_id':target}],
                    'summary':{'counts':{'total':1,'correct':1}},
                    'detection':{'ap50':.9,'ap50_95':.8},
                    'policy':{'classifier_confidence':.95}}))
            with self.assertRaisesRegex(ValueError,'identical locked test'):
                aggregate(paths,root/'aggregate.json')


if __name__=='__main__': unittest.main()
