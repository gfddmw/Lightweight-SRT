"""CPU-only integrity checks; fixture text/features are invented, never Test data."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('sentence_finetuning', ROOT / 'scripts/train/finetune_chinese_sentence_t5.py')
trainer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trainer)
torch = trainer.torch
from scripts.feature_extraction import cache_sentence_recognition as cache_worker


class SentenceFinetuningIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.annotations = {
            'a': {'split': 'dev', 'gloss': '我 4 岁', 'char': '我 四 岁 。', 'length': 30},
            'b': {'split': 'dev', 'gloss': '你 明天 去', 'char': '你 明 天 去 。', 'length': 60},
            't': {'split': 'train', 'gloss': '他 来', 'char': '他 来 。', 'length': 20},
            'x': {'split': 'test', 'gloss': '禁止读取', 'char': '禁止读取', 'length': 20}}
        self.annotations_path = self.root / 'data/CSL/csl-daily.json'
        trainer.write_json(self.annotations_path, self.annotations)
        self.assets = self.root / 'android/app/src/main/assets'
        self.assets.mkdir(parents=True)
        self.model = self.assets / 'csl_daily_holistic77_residual020_v1.ptl'
        self.model.write_bytes(b'invented deployed model')
        self.vocab = self.assets / 'csl_daily_gloss_vocab.txt'
        self.vocab.write_text('invented vocabulary', encoding='utf8')
        self.manifest_path = self.model.with_suffix('.ptl.manifest.json')
        self.model_manifest = {'output_sha256': trainer.sha256(self.model), 'decoder': {'blank_id': 9},
                               'source_checkpoint_sha256': 'a' * 64}
        trainer.write_json(self.manifest_path, self.model_manifest)
        self.features = self.root / 'processed/csl_daily/skeletons77'
        self.features.mkdir(parents=True)
        for sample_id in ['a', 'b']:
            (self.features / (sample_id + '.npy')).write_bytes(('invented feature ' + sample_id).encode())
        entries = [(k, trainer.sha256(self.features / (k + '.npy'))) for k in ['a', 'b']]
        self.cache_path = self.root / 'dev-recognition.json'
        self.cache = {'complete': True, 'identity': {
            'schema_version': 1, 'split': 'dev', 'samples': 2, 'selection_ids': ['a', 'b'],
            'selection_sha256': cache_worker.json_digest(['a', 'b']), 'full_selection_samples': 2,
            'stratified_limit': 0, 'pilot_limit': 0, 'features_sha256': cache_worker.json_digest(entries),
            'annotations_sha256': trainer.sha256(self.annotations_path), 'model_sha256': trainer.sha256(self.model),
            'calibration_manifest_sha256': trainer.sha256(self.manifest_path), 'decoder': self.model_manifest['decoder'],
            'vocabulary_sha256': trainer.sha256(self.vocab), 'torch_runtime': '1.13.1+cpu', 'device': 'cpu'},
            'records': [dict(sample_id=k, split='dev', reference_gloss=' '.join(self.annotations[k]['gloss'].split()),
                             reference_text=''.join(self.annotations[k]['char'].split()), predicted_gloss='',
                             feature_sha256=h, candidates=[]) for k, h in entries]}

    def read_cache(self):
        trainer.write_json(self.cache_path, self.cache)
        return trainer.read_recognition(self.cache_path, 'dev', self.annotations, root=self.root)

    def test_cache_validates_actual_features_and_preserves_blank_rows(self):
        self.assertEqual([r['sample_id'] for r in self.read_cache()], ['a', 'b'])
        (self.features / 'a.npy').write_bytes(b'changed feature')
        with self.assertRaisesRegex(ValueError, 'feature'):
            self.read_cache()

    def test_cache_changed_calibration_manifest_is_rejected(self):
        self.model_manifest['decoder']['blank_id'] = 8
        trainer.write_json(self.manifest_path, self.model_manifest)
        with self.assertRaisesRegex(ValueError, 'calibration'):
            self.read_cache()

    def test_cache_complete_marker_cannot_hide_wrong_count(self):
        self.cache['records'].pop()
        with self.assertRaisesRegex(ValueError, 'count|selection'):
            self.read_cache()

    def test_cache_duplicate_or_test_ids_are_rejected_before_feature_reads(self):
        for invalid in [['a', 'a'], ['a', 'x']]:
            with self.subTest(ids=invalid):
                self.cache['identity']['selection_ids'] = invalid
                self.cache['identity']['selection_sha256'] = cache_worker.json_digest(invalid)
                with self.assertRaisesRegex(ValueError, 'selection|split'):
                    self.read_cache()

    def test_cache_wrong_reference_and_model_hash_are_rejected(self):
        self.cache['records'][0]['reference_text'] = '我五岁。'
        with self.assertRaisesRegex(ValueError, 'reference'):
            self.read_cache()
        self.cache['records'][0]['reference_text'] = '我四岁。'
        self.cache['identity']['model_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'model'):
            self.read_cache()

    def test_audited_source_gpu_cache_is_valid_without_cpu_runtime_requirement(self):
        for index in range(18):
            self.annotations['d%02d' % index] = {'split': 'dev', 'gloss': '他 来', 'char': '他 来 。', 'length': 20}
        trainer.write_json(self.annotations_path, self.annotations)
        identity = self.cache['identity']
        identity.update(annotations_sha256=trainer.sha256(self.annotations_path), full_selection_samples=20, pilot_limit=2,
                        source_checkpoint_sha256=self.model_manifest['source_checkpoint_sha256'],
                        device='cuda', torch_runtime='2.7.1+cu118')
        ids = [k for k, _ in cache_worker.select_samples(self.annotations, 'dev')]
        parity = {'checkpoint_sha256': self.model_manifest['source_checkpoint_sha256'],
                  'deployed_ptl_sha256': self.model_manifest['output_sha256'], 'parity_samples': 20,
                  'top1_mismatches': 0, 'top3_mismatches': 0,
                  'records': [dict(sample_id=k, top1_equal=True, top3_token_ids_equal=True) for k in ids]}
        parity_path = self.root / 'runtime-parity.json'
        trainer.write_json(parity_path, parity)
        identity['runtime_parity_sha256'] = trainer.sha256(parity_path)
        self.assertEqual(len(self.read_cache()), 2)
        parity['top3_mismatches'] = 1
        trainer.write_json(parity_path, parity)
        identity['runtime_parity_sha256'] = trainer.sha256(parity_path)
        with self.assertRaisesRegex(ValueError, 'parity'):
            self.read_cache()

    def test_cache_aggregate_hash_and_annotation_changes_are_rejected(self):
        self.cache['identity']['features_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'feature'):
            self.read_cache()
        trainer.write_json(self.annotations_path, dict(self.annotations, new='changed'))
        with self.assertRaisesRegex(ValueError, 'annotations'):
            self.read_cache()

    def test_all_blank_dev_never_tokenizes_or_generates_and_counts_failures(self):
        class NoGeneration:
            def eval(self):
                return self
            def generate(self, **kwargs):
                raise AssertionError('Blank recognition must not call the model')
        rows = [dict(sample_id='a', gloss=' ', target='我四岁。', candidates=[], kind='recognized_dev'),
                dict(sample_id='b', gloss='', target='你明天去。', candidates=[], kind='recognized_dev')]
        encoded = trainer.tokenize(rows, None, 128, 96)
        summary, records = trainer.evaluate(NoGeneration(), encoded, None, torch.device('cpu'), [])
        self.assertEqual([r['status'] for r in records], ['empty_recognition', 'empty_recognition'])
        self.assertEqual(summary['total_samples'], 2)
        self.assertEqual(summary['failed_samples'], 2)
        self.assertEqual(summary['character_error_rate'], 1)
        self.assertEqual(summary['guard_coverage'], 0)
        self.assertEqual(summary['critical_facts']['sample_count'], 2)
        self.assertEqual(summary['critical_facts']['critical_exact_rate'], 0)
        self.assertEqual(summary['guarded_all_samples']['critical_facts']['critical_exact_rate'], 0)

    def test_mixed_blank_dev_retains_order_and_all_denominators(self):
        tokenizer = trainer.load_tokenizer(ROOT / 'pretrained/chinese_t5_small_17b1480')
        class FixedGeneration:
            def eval(self):
                return self
            def generate(self, **kwargs):
                self.batch_size = len(kwargs['input_ids'])
                return torch.tensor([[101] + trainer.encode_target('我四岁。', tokenizer, 96)])
        rows = [dict(sample_id='b', gloss='', target='你明天去。', candidates=[], kind='recognized_dev'),
                dict(sample_id='a', gloss='我 4 岁', target='我四岁。', candidates=[], kind='recognized_dev')]
        model = FixedGeneration()
        summary, records = trainer.evaluate(model, trainer.tokenize(rows, tokenizer, 128, 96), tokenizer, torch.device('cpu'), [])
        self.assertEqual(model.batch_size, 1)
        self.assertEqual([r['sample_id'] for r in records], ['b', 'a'])
        self.assertEqual(summary['overall_exact_sentence_accuracy'], .5)
        self.assertEqual(summary['guard_coverage'], .5)
        self.assertEqual(summary['critical_facts']['sample_count'], 2)
        self.assertEqual(summary['guarded_all_samples']['critical_facts']['sample_count'], 2)

    def make_identity(self):
        pretrained = self.root / 'pretrained'
        pretrained.mkdir(exist_ok=True)
        for name in ['pytorch_model.bin', 'config.json', 'vocab.txt']:
            (pretrained / name).write_bytes(name.encode())
        args = argparse.Namespace(pretrained=pretrained, clean_epochs=6, noise_epochs=6, batch_size=6,
                                  accumulation=8, learning_rate=.0003, max_source=256, max_target=96,
                                  train_limit=0, dev_limit=0, noise_cache=None, dev_cache=None)
        return args, trainer.build_run_identity(args, self.annotations_path, ['t'], ['a', 'b'], torch.device('cpu'))

    def test_resume_changed_limit_is_rejected_before_any_output_write(self):
        args, identity = self.make_identity()
        output = self.root / 'run'
        output.mkdir()
        trainer.write_json(output / 'run-input-identity.json', identity)
        torch.save({'run_input_identity': identity, 'rng_state': trainer.capture_rng_state()}, output / 'last.pt')
        (output / 'training-manifest.json').write_text('original', encoding='utf8')
        before = {p.name: p.read_bytes() for p in output.iterdir()}
        args.dev_limit = 1
        changed = trainer.build_run_identity(args, self.annotations_path, ['t'], ['a'], torch.device('cpu'))
        with self.assertRaisesRegex(ValueError, 'identity'):
            trainer.read_resume_checkpoint(output, changed)
        self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_identity_pins_cache_content_and_pretrained_vocabulary(self):
        args, first = self.make_identity()
        args.dev_cache = self.cache_path
        trainer.write_json(self.cache_path, self.cache)
        second = trainer.build_run_identity(args, self.annotations_path, ['t'], ['a', 'b'], torch.device('cpu'))
        self.cache['records'][0]['predicted_gloss'] = '我 4 岁'
        trainer.write_json(self.cache_path, self.cache)
        third = trainer.build_run_identity(args, self.annotations_path, ['t'], ['a', 'b'], torch.device('cpu'))
        self.assertNotEqual(first, second)
        self.assertNotEqual(second, third)
        (args.pretrained / 'vocab.txt').write_bytes(b'changed')
        self.assertNotEqual(third, trainer.build_run_identity(args, self.annotations_path, ['t'], ['a', 'b'], torch.device('cpu')))

    def test_identity_pins_source_format_and_augmentation_content_and_ratio(self):
        args,first=self.make_identity()
        args.source_format='plain'
        second=trainer.build_run_identity(args,self.annotations_path,['t'],['a','b'],torch.device('cpu'))
        self.assertNotEqual(first,second)
        args.augmentation_file=self.root/'aug.json'
        args.augmentation_file.write_text('{"records": []}',encoding='utf8')
        args.augmentation_ratio=.5
        third=trainer.build_run_identity(args,self.annotations_path,['t'],['a','b'],torch.device('cpu'))
        args.augmentation_file.write_text('{"records": [1]}',encoding='utf8')
        fourth=trainer.build_run_identity(args,self.annotations_path,['t'],['a','b'],torch.device('cpu'))
        self.assertNotEqual(second,third)
        self.assertNotEqual(third,fourth)
        args.augmentation_ratio=1.
        self.assertNotEqual(fourth,trainer.build_run_identity(args,self.annotations_path,['t'],['a','b'],torch.device('cpu')))

    def test_tokenization_accepts_plain_mode_without_changing_targets(self):
        tokenizer=trainer.load_tokenizer(ROOT/'pretrained/chinese_t5_small_17b1480')
        rows=[dict(sample_id='t',gloss='他 来',target='他来。',candidates=[])]
        a=trainer.tokenize(rows,tokenizer,128,96)
        b=trainer.tokenize(rows,tokenizer,128,96,source_format='plain')
        self.assertNotEqual(a[0]['source_ids'],b[0]['source_ids'])
        self.assertEqual(a[0]['target_ids'],b[0]['target_ids'])

    def test_synthetic_sampling_replaces_clean_rows_to_hold_optimizer_budget(self):
        clean=[dict(sample_id=str(i),kind='clean') for i in range(10)]
        augmented=[dict(sample_id='aug'+str(i),kind='augmented',transform={'kind':'person' if i<8 else 'time'}) for i in range(10)]
        mixed=trainer.sample_augmented_clean(clean,augmented,.5)
        self.assertEqual(len(mixed),len(clean))
        self.assertEqual(sum(r['kind']=='augmented' for r in mixed),5)
        self.assertEqual(trainer.sample_augmented_clean(clean,[],0),clean)

    def test_legacy_checkpoint_is_explicitly_unsupported(self):
        _, identity = self.make_identity()
        torch.save({'epoch': 1}, self.root / 'last.pt')
        with self.assertRaisesRegex(ValueError, 'legacy|unsupported'):
            trainer.read_resume_checkpoint(self.root, identity)

    def test_matching_resume_identity_is_accepted_without_writes(self):
        _, identity = self.make_identity()
        trainer.write_json(self.root / 'run-input-identity.json', identity)
        torch.save({'run_input_identity': identity, 'rng_state': trainer.capture_rng_state(include_cuda=False),
                    'epoch': 3}, self.root / 'last.pt')
        before = (self.root / 'last.pt').read_bytes()
        self.assertEqual(trainer.read_resume_checkpoint(self.root, identity)['epoch'], 3)
        self.assertEqual((self.root / 'last.pt').read_bytes(), before)

    def test_resume_rejects_missing_cuda_rng_before_writes(self):
        _, identity = self.make_identity()
        identity['runtime'].update(device='cuda', cuda_devices=1)
        trainer.write_json(self.root / 'run-input-identity.json', identity)
        torch.save({'run_input_identity': identity, 'rng_state': trainer.capture_rng_state(include_cuda=False)}, self.root / 'last.pt')
        with self.assertRaisesRegex(ValueError, 'RNG'):
            trainer.read_resume_checkpoint(self.root, identity)

    def test_python_and_torch_cpu_rng_restore_repeats_sampling_and_dropout(self):
        saved = trainer.capture_rng_state(include_cuda=False)
        expected = (random.choices(['clean', 'noisy'], weights=[1, 3], k=20),
                    torch.nn.functional.dropout(torch.ones(32), .5, training=True))
        random.random(); torch.rand(4)
        trainer.restore_rng_state(saved)
        actual = (random.choices(['clean', 'noisy'], weights=[1, 3], k=20),
                  torch.nn.functional.dropout(torch.ones(32), .5, training=True))
        self.assertEqual(expected[0], actual[0])
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_warm_start_loads_same_weights_and_records_parent_without_optimizer(self):
        model = torch.nn.Linear(2, 2)
        config = {'vocab_size': 12, 'd_model': 2, 'num_layers': 1, 'num_decoder_layers': 1,
                  'num_heads': 1, 'd_kv': 2, 'd_ff': 4, 'eos_token_id': 102,
                  'decoder_start_token_id': 101, 'pad_token_id': 0}
        path = self.root / 'parent.pt'
        torch.save({'model': model.state_dict(), 'config': config, 'epoch': 6, 'phase': 'clean',
                    'optimizer': {'ignored': True}}, path)
        target = torch.nn.Linear(2, 2)
        provenance = trainer.load_initial_checkpoint(target, path, config)
        self.assertTrue(all(torch.equal(v, target.state_dict()[k]) for k, v in model.state_dict().items()))
        self.assertEqual(provenance['sha256'], trainer.sha256(path))
        self.assertEqual(provenance['parent_epoch'], 6)
        self.assertEqual(provenance['parent_phase'], 'clean')
        self.assertNotIn('optimizer', provenance)
        changed = dict(config, eos_token_id=1)
        with self.assertRaisesRegex(ValueError, 'config|token'):
            trainer.load_initial_checkpoint(target, path, changed)


if __name__ == '__main__':
    unittest.main()
