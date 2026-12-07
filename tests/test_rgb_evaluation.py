"""Guards against misleading end-to-end counts and mixing comparison policies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from evaluation.rgb.identity import match_identity, validate_provenance
from evaluation.rgb.replay import replay, validate_source
from evaluation.rgb.report import build, score_condition, timeout_attempts
from extensions.vision_rgb_v1.dataset import sha256
from extensions.vision_rgb_v1.pipeline import Candidate, Policy


class RGBEvaluationTests(unittest.TestCase):
    def test_in_progress_or_missing_rows_are_not_final_failures(self):
        source = {'status': 'running', 'requested_count': 1,
                  'requested_target_ids': ['P001'], 'targets': [{'target_id': 'P001'}]}
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            validate_source(source)
        source['status'] = 'completed'
        source['targets'] = []
        with self.assertRaisesRegex(ValueError, 'every inspection target'):
            validate_source(source)

    def test_report_rejects_unfinished_acquisition(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entry = self.fixture_entry(root, 'first')
            source_path = Path(entry['result'])
            source = json.loads(source_path.read_text())
            source['status'] = 'pending'
            source_path.write_text(json.dumps(source))
            index = root / 'index.json'
            index.write_text(json.dumps({'acquisitions': [entry]}))
            with self.assertRaisesRegex(ValueError, 'unfinished'):
                build(index, root / 'out', allow_incomplete=True)

    def test_mobile_scene_sha_alias_detects_changed_scene_xml(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('scene.xml', 'world.xml'):
                (root / name).write_text('<mujoco/>')
            manifest_path = root / 'manifest.json'
            manifest_path.write_text(json.dumps({'scene_id': 'scene',
                'assets': {'profiles': {'realistic': {'world': 'world.xml', 'mjcf': 'scene.xml'}}}}))
            source_path = root / 'result.json'
            source = {'scene_id': 'scene', 'source': {'scene_sha256': sha256(root / 'scene.xml')}}
            source_path.write_text(json.dumps(source))
            replay_data = {'scene_id': 'scene', 'source_result_sha256': sha256(source_path)}
            (root / 'scene.xml').write_text('<mujoco changed="true"/>')
            with patch('evaluation.rgb.identity.ROOT', root):
                with self.assertRaisesRegex(ValueError, 'scene mjcf changed'):
                    validate_provenance(source, replay_data, source_path, manifest_path)

    def test_state_match_on_another_fitting_is_not_correct(self):
        ids = ['P001', 'P002', 'P003', 'P004']
        records = {
            tid: {'capture_status': 'captured', 'assessment': {
                'status': 'assessed', 'prediction': 'sealed'}} for tid in ids}
        records['P003']['assessment'] = {'status': 'hold', 'prediction': None}
        records['P004'] = {'capture_status': 'not_captured', 'assessment': None}
        identities = {tid: {'selected_identity': identity} for tid, identity in zip(
            ids, ['requested_target', 'other_target', 'none', 'not_captured'])}
        result = score_condition(ids, records, identities,
                                 {tid: {'state': 'sealed'} for tid in ids})
        self.assertEqual((result['correct'], result['wrong_target'], result['hold'],
                          result['not_captured']), (1, 1, 1, 1))
        self.assertEqual(result['correct_fraction_all_targets'], .25)

    def test_identity_uses_best_matching_physical_plate(self):
        assessment = {'selected_index': 0, 'candidates': [{'xyxy': [10, 10, 30, 30]}]}
        result = match_identity('P001', assessment,
                                {'P001': [60, 60, 80, 80], 'P002': [10, 10, 30, 30]})
        self.assertEqual(result['selected_identity'], 'other_target')
        self.assertEqual(result['selected_target_id'], 'P002')

    def test_missing_saved_image_is_not_counted_as_navigation_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / 'result.json'
            src.write_text(json.dumps({'requested_target_ids': ['P001'], 'requested_count': 1,
                'scene_id': 'scene', 'targets': [{'target_id': 'P001', 'capture_status': 'captured',
                'image_path': 'lost.png'}]}))
            with self.assertRaisesRegex(FileNotFoundError, 'captured image missing'):
                replay(src, root / 'det.pt', root / 'cls.pt', root / 'out', Policy())
            self.assertFalse((root / 'out').exists())

    def test_old_predictions_do_not_enter_rgb_replay(self):
        class Detector:
            def detect(self, image):
                return [Candidate((20, 20, 80, 80), .99)]
        class Classifier:
            def classify(self, image):
                return {'sealed': .999, 'missing': .001}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new('RGB', (100, 100), (100, 100, 100)).save(root / 'frame.png')
            for role in ('det', 'cls'):
                (root / f'{role}.pt').write_bytes(b'fake adapter weights')
            src = root / 'result.json'
            src.write_text(json.dumps({'requested_target_ids': ['P001'], 'requested_count': 1,
                'scene_id': 'scene', 'method': 'B', 'targets': [{'target_id': 'P001',
                'image_path': 'frame.png', 'prediction': 'missing',
                'camera': {'truth': 'missing', 'position': [999, 999, 999]}}]}))
            result = replay(src, root / 'det.pt', root / 'cls.pt', root / 'out', Policy(),
                            detector=Detector(), classifier=Classifier())
            self.assertEqual(result['records'][0]['assessment']['prediction'], 'sealed')

    def test_timeout_sums_actual_attempt_duration_not_nominal_budget(self):
        source = {'targets': [{'raw_navigation_attempts': [
            {'status': 'succeeded', 'wall_elapsed_s': 10},
            {'status': 'timeout', 'wall_elapsed_s': 180.12}]}],
            'return_home': {'raw': {'status': 'timeout', 'wall_elapsed_s': 180.03}}}
        result = timeout_attempts(source)
        self.assertEqual(result['target_timeout_attempts'], 1)
        self.assertAlmostEqual(result['target_timeout_wall_s'] + result['return_timeout_wall_s'], 360.15)

    def fixture_entry(self, root, name, classifier_sha='same'):
        sid = 'I100_bent_04_facilities_01'
        folder = root / name
        folder.mkdir()
        ids = [f'P{i:03d}' for i in range(1, 101)]
        manifest = {'scene_id': sid, 'inspection_sets': {str(n): ids[:n] for n in (25, 50, 100)}}
        source = {'scene_id': sid, 'method': 'A0' if name == 'first' else 'A1',
                  'requested_count': 100, 'requested_target_ids': ids,
                  'targets': [{'target_id': tid} for tid in ids]}
        (folder / 'manifest.json').write_text(json.dumps(manifest))
        (folder / 'result.json').write_text(json.dumps(source))
        (folder / 'truth.json').write_text(json.dumps({'scene_id': sid,
            'targets': {tid: {'state': 'sealed'} for tid in ids}}))
        replay_data = {'scene_id': sid, 'source_result_sha256': sha256(folder / 'result.json'),
            'detector_sha256': 'same', 'classifier_sha256': classifier_sha, 'policy': {},
            'records': [{'requested_target_id': tid, 'capture_status': 'not_captured', 'assessment': None} for tid in ids]}
        (folder / 'replay.json').write_text(json.dumps(replay_data))
        (folder / 'identity.json').write_text(json.dumps({'scene_id': sid,
            'source_result_sha256': sha256(folder / 'result.json'),
            'replay_sha256': sha256(folder / 'replay.json'),
            'manifest_sha256': sha256(folder / 'manifest.json'),
            'rows': [{'target_id': tid, 'selected_identity': 'not_captured'} for tid in ids]}))
        return {key: str(folder / (key + '.json')) for key in ('result', 'replay', 'identity', 'manifest', 'truth')}

    def test_fixed_100_is_subsetted_and_partial_table_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / 'index.json'
            index.write_text(json.dumps({'acquisitions': [self.fixture_entry(root, 'first')]}))
            with self.assertRaisesRegex(ValueError, '42 of 45'):
                build(index, root / 'must_not_write')
            report = build(index, root / 'partial', allow_incomplete=True)
            self.assertEqual([r['n'] for r in report['rows']], [25, 50, 100])
            self.assertFalse(report['complete_45_conditions'])
            self.assertEqual([r['not_captured'] for r in report['rows']], [25, 50, 100])

    def test_comparison_rejects_mixed_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / 'index.json'
            index.write_text(json.dumps({'acquisitions': [self.fixture_entry(root, 'first'),
                self.fixture_entry(root, 'second', classifier_sha='different')]}))
            with self.assertRaisesRegex(ValueError, 'identical weights'):
                build(index, root / 'out', allow_incomplete=True)


if __name__ == '__main__':
    unittest.main()
