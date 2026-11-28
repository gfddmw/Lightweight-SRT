import copy
import unittest
from scripts.evaluation import run_qwen_sentence_baseline as q

class QwenSentenceBaselineTests(unittest.TestCase):
    def fixture(self):
        annotations={'a':dict(split='train',gloss='我 去',char='我 去 。'),
                     'v':dict(split='dev',gloss='他 来',char='他 来 。'),
                     'x':dict(split='test',gloss='禁止',char='禁止')}
        selection=dict(split='dev',test_used=False,sample_ids=['v'])
        cache=dict(complete=True,identity={'split':'dev'},records=[dict(sample_id='v',split='dev',reference_gloss='他 来',reference_text='他来。',predicted_gloss='他 到',candidates=[])])
        return annotations,selection,cache

    def test_dev_selection_rejects_test_and_changed_references(self):
        a,s,c=self.fixture();rows=q.prepare_rows(a,s,c)
        self.assertEqual(rows['gold_gloss'][0]['input_gloss'],'他 来')
        self.assertEqual(rows['recognized_gloss'][0]['input_gloss'],'他 到')
        s['sample_ids']=['x']
        with self.assertRaises(ValueError):q.prepare_rows(a,s,c)
        s['sample_ids']=['v'];c['records'][0]['reference_text']='你来。'
        with self.assertRaises(ValueError):q.prepare_rows(a,s,c)

    def test_prompt_contains_only_train_examples_and_current_gloss(self):
        examples=[dict(sample_id='a',gloss='我 去',target='我去。',split='train')]
        row=dict(input_gloss='未知 词',reference_text='DEV答案绝不可进入提示')
        payload=q.build_payload(row,examples,seed=43)
        self.assertNotIn(row['reference_text'],str(payload))
        self.assertIn('未知 词',str(payload));self.assertIn('我去。',str(payload))
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        examples[0]['split']='dev'
        with self.assertRaises(ValueError):q.build_payload(row,examples,seed=43)

    def test_endpoint_must_be_literal_loopback_and_no_proxy(self):
        self.assertEqual(q.validate_endpoint('http://127.0.0.1:18087'),'http://127.0.0.1:18087')
        for value in ['https://example.com','http://127.0.0.1.evil.test','http://user:secret@127.0.0.1','http://localhost:80/path','http://0.0.0.0:18087']:
            with self.subTest(value=value),self.assertRaises(ValueError):q.validate_endpoint(value)

    def response(self,text='我去学校。',finish='stop',reasoning=None):
        return {'choices':[{'finish_reason':finish,'message':{'content':text,'reasoning_content':reasoning}}]}

    def test_response_rejects_thinking_truncation_meta_and_counts_abstention(self):
        self.assertEqual(q.parse_response(self.response()),('我去学校。','success'))
        self.assertEqual(q.parse_response(self.response('无法确定')),('','abstain'))
        for response in [self.response(finish='length'),self.response('<think>思考</think>我去学校。'),self.response(reasoning='隐藏的推理'),self.response('译文：我去学校。'),self.response('')]:
            with self.subTest(response=response),self.assertRaises(ValueError):q.parse_response(response)

    def test_resume_rejects_identity_change_wrong_order_and_duplicates(self):
        expected={'prompt':'frozen','ids':['a','b']};cached=dict(identity=expected,records=[{'sample_id':'a'}])
        q.validate_resume(cached,expected,['a','b'])
        changed=copy.deepcopy(cached);changed['identity']['prompt']='changed'
        with self.assertRaises(ValueError):q.validate_resume(changed,expected,['a','b'])
        for ids in [['b'],['a','a']]:
            with self.assertRaises(ValueError):q.validate_resume(dict(identity=expected,records=[{'sample_id':x} for x in ids]),expected,['a','b'])

    def test_resume_binds_setting_and_exact_input_reference_and_evidence(self):
        identity={'ids':['v']};row=dict(sample_id='v',input_gloss='他 到',reference_gloss='他 来',reference_text='他来。',candidates=[])
        cached=dict(identity=identity,setting='recognized_gloss',records=[row])
        q.validate_resume(cached,identity,['v'],setting='recognized_gloss',rows=[row])
        with self.assertRaises(ValueError):q.validate_resume(cached,identity,['v'],setting='gold_gloss',rows=[row])
        changed=copy.deepcopy(cached);changed['records'][0]['input_gloss']='他 来'
        with self.assertRaises(ValueError):q.validate_resume(changed,identity,['v'],setting='recognized_gloss',rows=[row])

if __name__=='__main__':unittest.main()
