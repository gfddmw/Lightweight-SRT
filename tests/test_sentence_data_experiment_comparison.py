"""Model-choice provenance checks with invented Dev records, no models/GPU."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.evaluation.compare_sentence_data_experiments import compare_runs

class SentenceDataExperimentComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def fixture(self,label,score=1.,split='dev',reference='示例。'):
        p=self.root/label;p.mkdir();data=b'invented checkpoint';(p/'selected-checkpoint.pt').write_bytes(data)
        result=dict(checkpoint='best.pt',selection_score=score,populations={k:{} for k in ['gold_gloss','recognized_gloss']})
        manifest=dict(complete=True,split=split,test_used=split!='dev',selected=result,
            selected_checkpoint_sha256=hashlib.sha256(data).hexdigest(),guard_source_sha256='frozen-rule')
        (p/'selection-manifest.json').write_text(json.dumps(manifest),encoding='utf8')
        for k in ['gold_gloss','recognized_gloss']:
            (p/('best-'+k+'.json')).write_text(json.dumps([dict(sample_id='invented',reference_text=reference,input_gloss='示例')]),encoding='utf8')
        return label,p,p

    def test_previous_can_win_overall_but_continuation_is_validated_separately(self):
        result=compare_runs([self.fixture('previous',3.),self.fixture('control',1.),self.fixture('augmented',2.)])
        self.assertEqual(result['selected']['label'],'previous')
        self.assertEqual(result['selected_continuation']['label'],'augmented')

    def test_heldout_split_and_different_references_are_rejected(self):
        with self.assertRaises(ValueError):compare_runs([self.fixture('test-source',split='test')])
        with self.assertRaises(ValueError):compare_runs([self.fixture('a'),self.fixture('b',reference='不同。')])

    def test_changed_selected_checkpoint_is_rejected(self):
        item=self.fixture('changed');(item[2]/'selected-checkpoint.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint'):compare_runs([item])

if __name__=='__main__':unittest.main()
