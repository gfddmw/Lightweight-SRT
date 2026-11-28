"""Train-only selection, evidence semantics and resumable cache integrity."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/feature_extraction/cache_sentence_recognition.py'


class SentenceRecognitionCacheTests(unittest.TestCase):
    def test_atomic_checkpoint_survives_transient_windows_reader_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            path.write_text('{"old":true}', encoding="utf-8")
            actual_replace = Path.replace
            attempts = []
            def replace_after_reader_closes(source, destination):
                attempts.append(1)
                if len(attempts) < 3:
                    raise PermissionError("transient Windows sharing violation")
                return actual_replace(source, destination)
            with patch.object(Path, "replace", replace_after_reader_closes), patch.object(self.cache.time, "sleep") as pause:
                self.cache.write_json(path, {"complete": True, "records": ["preserved"]})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["records"], ["preserved"])
            self.assertEqual(pause.call_count, 2)

    @classmethod
    def setUpClass(cls):
        if SCRIPT.exists():
            spec = importlib.util.spec_from_file_location('recognition_cache', SCRIPT)
            cls.cache = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.cache)

    def setUp(self):
        self.assertTrue(SCRIPT.exists(), 'Recognition cache implementation is missing')

    def test_train_unique_pairs_and_dev_all_are_deterministic(self):
        rows = {'z': {'split': 'train', 'gloss': '我 4 岁', 'char': '我 四 岁'},
                'a': {'split': 'train', 'gloss': '我 4 岁', 'char': '我 四 岁'},
                'b': {'split': 'train', 'gloss': '我 5 岁', 'char': '我 五 岁'},
                'd': {'split': 'dev', 'gloss': '我 4 岁', 'char': '我 四 岁'},
                'e': {'split': 'dev', 'gloss': '我 4 岁', 'char': '我 四 岁'},
                't': {'split': 'test', 'gloss': '你 4 岁', 'char': '你 四 岁'}}
        self.assertEqual([k for k, _ in self.cache.select_samples(rows, 'train')], ['a', 'b'])
        self.assertEqual([k for k, _ in self.cache.select_samples(rows, 'dev')], ['d', 'e'])
        with self.assertRaisesRegex(ValueError, 'train|dev'):
            self.cache.select_samples(rows, 'test')

    def test_candidate_weights_are_over_returned_three_and_not_confidence(self):
        evidence = self.cache.make_evidence(
            [{'tokens': [1], 'score': -100.0}, {'tokens': [2], 'score': -101.0},
             {'tokens': [3], 'score': -102.0}], ['', '我', '你', '他'], 20)
        self.assertAlmostEqual(sum(r['relative_weight'] for r in evidence['candidates']), 1)
        self.assertAlmostEqual(evidence['confidence'], math.exp(-5))
        self.assertEqual(evidence['predicted_gloss'], '我')
        self.assertEqual(evidence['candidates'][0]['token_ids'], [1])
        self.assertGreater(evidence['candidates'][0]['relative_weight'], evidence['confidence'])

    def test_resume_rejects_identity_changes_and_non_prefix_or_test_rows(self):
        samples = [('a', {'split': 'dev'}), ('b', {'split': 'dev'})]
        identity = {'split': 'dev', 'model_sha256': 'a'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cache.json'
            self.cache.write_json(path, {'identity': identity, 'complete': False,
                                         'records': [{'sample_id': 'a', 'split': 'dev'}]})
            self.assertEqual(len(self.cache.read_resume(path, identity, samples)), 1)
            with self.assertRaisesRegex(ValueError, 'identity'):
                self.cache.read_resume(path, dict(identity, model_sha256='b'), samples)
            for records, complete in [([{'sample_id': 'b', 'split': 'dev'}], False),
                                      ([{'sample_id': 'a', 'split': 'test'}], False),
                                      ([{'sample_id': 'a', 'split': 'dev'}], True)]:
                self.cache.write_json(path, {'identity': identity, 'complete': complete, 'records': records})
                with self.assertRaises(ValueError):
                    self.cache.read_resume(path, identity, samples)

    def test_decode_uses_frozen_calibration_and_real_nbest(self):
        import torch
        logits = torch.tensor([[0., 4., 1.], [4., 0., 1.], [0., 1., 4.]])
        decoder = dict(blank_id=0, temperature=1.9, blank_bias=-.16,
                       beam_width=10, token_top_k=3, token_min_id=1, token_max_id=2)
        evidence = self.cache.decode_logits(logits, ['', '我', '你'], decoder)
        self.assertEqual(evidence['predicted_gloss'], '我 你')
        self.assertEqual(len(evidence['candidates']), 3)
        self.assertAlmostEqual(sum(c['relative_weight'] for c in evidence['candidates']), 1)

    def test_feature_digest_tracks_bytes_and_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'a.npy').write_bytes(b'abc')
            first, entries = self.cache.hash_features([('a', {})], folder)
            self.assertEqual(entries[0][0], 'a')
            (folder / 'a.npy').write_bytes(b'abd')
            second, _ = self.cache.hash_features([('a', {})], folder)
            self.assertNotEqual(first, second)

    def test_stratified_selection_is_reproducible_representative_and_split_safe(self):
        samples = [(f'S{i:06d}_P{i % 4:04d}_T00',
                    dict(split='train', gloss=('我 不 上网' if i % 2 else '你 4 岁'),
                         char=str(i), length=20 + i * 8)) for i in range(100)]
        chosen = self.cache.stratified_subset(samples, 20)
        self.assertEqual(chosen, self.cache.stratified_subset(list(reversed(samples)), 20))
        self.assertEqual(len(chosen), 20)
        self.assertEqual(len({k for k, _ in chosen}), 20)
        self.assertGreaterEqual(len({k.split('_')[1] for k, _ in chosen}), 3)
        self.assertGreaterEqual(len({m['length'] // 100 for _, m in chosen}), 5)
        with self.assertRaisesRegex(ValueError, 'split'):
            self.cache.stratified_subset(samples + [('test', dict(split='test', gloss='', length=20))], 20)

    def test_noise_summary_counts_real_word_edits(self):
        rows = [{'reference_gloss': '我 4 岁', 'predicted_gloss': '我 5 岁', 'recognition_ms': 10},
                {'reference_gloss': '你 不 上网', 'predicted_gloss': '你 上网', 'recognition_ms': 20}]
        summary = self.cache.summarize(rows)
        self.assertEqual(summary['samples'], 2)
        self.assertAlmostEqual(summary['noise_wer'], 2 / 6)
        self.assertEqual(summary['noisy_samples'], 2)

    def test_source_gpu_path_requires_pinned_checkpoint_and_successful_cpu_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'weights.pt'
            checkpoint.write_bytes(b'weights')
            manifest = dict(source_checkpoint_sha256=self.cache.sha256(checkpoint), output_sha256='ptl')
            parity = dict(checkpoint_sha256=manifest['source_checkpoint_sha256'], deployed_ptl_sha256='ptl',
                          parity_samples=20, top1_mismatches=0, top3_mismatches=0)
            self.cache.validate_source_checkpoint(checkpoint, manifest, parity)
            for key, value in [('top1_mismatches', 1), ('parity_samples', 2), ('deployed_ptl_sha256', 'changed')]:
                with self.assertRaises(ValueError):
                    self.cache.validate_source_checkpoint(checkpoint, manifest, dict(parity, **{key: value}))
            checkpoint.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                self.cache.validate_source_checkpoint(checkpoint, manifest, parity)


if __name__ == '__main__':
    unittest.main()
