import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'scripts/evaluation/evaluate_chinese_t5_frozen_test.py'
if MODULE.exists():
    spec = importlib.util.spec_from_file_location('frozen_test', MODULE)
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
else:
    F = None

class FrozenEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(F, 'frozen evaluation contracts are not implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        from unittest.mock import patch
        marker_patch = patch.object(F, 'FINAL_FREEZE_MARKER', self.directory/'final-freeze.json', create=True)
        marker_patch.start()
        self.addCleanup(marker_patch.stop)

    def fixture(self):
        d = self.directory
        for name in ['gloss_sentence_small.ptl', 'gloss_sentence_vocab.json', 'guard.py']:
            (d / name).write_text(name, encoding='utf-8')
        manifest = dict(model_sha256=F.sha256(d/'gloss_sentence_small.ptl'), vocabulary_sha256=F.sha256(d/'gloss_sentence_vocab.json'), guard_source_sha256=F.sha256(d/'guard.py'), use_recognition_alternatives=False)
        F.write_json(d/'gloss_sentence_manifest.json', manifest)
        F.write_json(d/'deployment-selection.json', dict(complete=True, split='dev', test_used=False, model_sha256=manifest['model_sha256'], selected=dict(model_sha256=manifest['model_sha256'], guard_source_sha256=manifest['guard_source_sha256'])))
        F.write_json(d/'final-freeze.json', dict(complete=True,deployment_selection_sha256=F.sha256(d/'deployment-selection.json'),model_sha256=manifest['model_sha256'],guard_sha256=manifest['guard_source_sha256']))
        return d

    def test_final_marker_is_mandatory_and_pins_final_deployment_model_and_guard(self):
        d=self.fixture()
        marker=d/'final-freeze.json'
        payload=F.read(marker)
        marker.unlink()
        with self.assertRaises((OSError,ValueError)): F.load_freeze(d,d/'guard.py')
        for key,value in [('complete',False),('deployment_selection_sha256','stale'),('model_sha256','stale'),('guard_sha256','stale')]:
            F.write_json(marker,dict(payload,**{key:value}))
            with self.assertRaises(ValueError): F.load_freeze(d,d/'guard.py')
        F.write_json(marker,payload)
        self.assertEqual(F.load_freeze(d,d/'guard.py')['final_freeze_sha256'],F.sha256(marker))

    def test_freeze_requires_complete_dev_selection_and_matching_assets(self):
        d = self.fixture()
        frozen = F.load_freeze(d, d/'guard.py')
        self.assertEqual(frozen['model_sha256'], F.sha256(d/'gloss_sentence_small.ptl'))
        (d/'gloss_sentence_small.ptl').write_text('changed')
        with self.assertRaises(ValueError): F.load_freeze(d, d/'guard.py')

    def test_freeze_rejects_unfinished_test_selected_and_partial_json(self):
        d = self.fixture()
        for payload in [dict(complete=False, split='dev', test_used=False), dict(complete=True, split='test', test_used=True)]:
            F.write_json(d/'deployment-selection.json', payload)
            with self.assertRaises(ValueError): F.load_freeze(d,d/'guard.py')
        (d/'deployment-selection.json').write_text('{')
        with self.assertRaises(ValueError): F.load_freeze(d,d/'guard.py')

    def test_test_selection_is_sorted_first_100_and_matches_prior_prefix(self):
        annotations = {f'id{i:03}':dict(split='test', gloss='甲', char='甲') for i in reversed(range(110))}
        annotations['train'] = dict(split='train')
        prior = [dict(sample_id=f'id{i:03}') for i in range(110)]
        selected = F.select_test100(annotations, prior)
        self.assertEqual([r[0] for r in selected], [r['sample_id'] for r in prior[:100]])
        prior[0]['sample_id']='different'
        with self.assertRaises(ValueError): F.select_test100(annotations, prior)

    def test_preparation_keeps_all_rows_guard_candidates_and_best_only_generation(self):
        candidates = [dict(gloss='甲',relative_weight=.5),dict(gloss='乙',relative_weight=.5)]
        rows = [dict(sample_id='a',reference_text='甲',reference_gloss='甲',predicted_gloss='甲',candidates=candidates,recognition_ms=12.),dict(sample_id='b',reference_text='乙',reference_gloss='乙',predicted_gloss='',candidates=[])]
        calls=[]
        def encoder(gloss, evidence, tokenizer, bound):
            calls.append(evidence)
            return [101,104,102]
        prepared = F.prepare_rows(rows, None, encoder, 256, False)
        self.assertEqual(prepared['gold_gloss'][0]['recognition_ms'],0.)
        self.assertEqual(prepared['recognized_gloss'][0]['recognition_ms'],12.)
        self.assertEqual(len(prepared['recognized_gloss']),2)
        self.assertEqual(prepared['recognized_gloss'][0]['candidates'], candidates)
        self.assertTrue(all(c == [] for c in calls))
        self.assertEqual(prepared['recognized_gloss'][1]['preparation_failure'],'empty_recognition')
        self.assertEqual(prepared['recognized_gloss'][1]['source_ids'],[])

    def test_main_rejects_unfrozen_before_any_test_recognition(self):
        from unittest.mock import patch
        with patch.object(F, 'recognize', side_effect=AssertionError('must not recognize before freeze')) as recognize:
            with self.assertRaises(FileNotFoundError):
                F.main(['--assets-dir', str(self.directory), '--recognize'])
            recognize.assert_not_called()

    def test_cache_rejects_resampling_identity_and_invalid_completion(self):
        identity=dict(selection_ids=['a','b'], split='test')
        F.validate_prefix([dict(sample_id='a')],identity,False)
        with self.assertRaises(ValueError): F.validate_prefix([dict(sample_id='a',split='dev')],identity,False)
        with self.assertRaises(ValueError): F.validate_prefix([dict(sample_id='b')],identity,False)
        with self.assertRaises(ValueError): F.validate_prefix([dict(sample_id='a')],identity,True)

    def test_guard_failures_count_empty_in_accepted_metrics(self):
        rows=[dict(reference_text='我喜欢你',raw_sentence='你喜欢我',raw_status='success',sentence='',status='ChangedCriticalMeaning',guard_failure='ChangedCriticalMeaning',generation_ms=1.,recognition_ms=2.)]
        summary=F.summarize_records(rows)
        self.assertEqual(summary['raw_all_samples']['successful_samples'],1)
        self.assertEqual(summary['accepted_all_samples']['failed_samples'],1)
        self.assertEqual(summary['accepted_all_samples']['character_error_rate'],1)
        self.assertGreater(summary['accepted_all_samples']['critical_facts']['missing_count'],0)

if __name__ == '__main__': unittest.main()




