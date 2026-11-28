import copy
import unittest

from src.common import sentence_pair_augmentation as aug


class SentencePairAugmentationTests(unittest.TestCase):
    def row(self,gloss='我 明天 去 学校',text='我明天去学校。',sample_id='a'):
        return dict(sample_id=sample_id,gloss=gloss,target=text,candidates=[],kind='clean')

    def test_person_and_time_change_both_sides(self):
        rows=aug.generate_variants(self.row())
        self.assertTrue(any(r['gloss']=='你 明天 去 学校' and r['target']=='你明天去学校。' for r in rows))
        self.assertTrue(any(r['gloss']=='我 昨天 去 学校' and r['target']=='我昨天去学校。' for r in rows))
        self.assertTrue(all(r['parent_id']=='a' and r['split']=='train' and r['kind']=='augmented' for r in rows))

    def test_compound_pronouns_are_not_partially_rewritten(self):
        rows=aug.generate_variants(self.row('我们 喜欢 学校','我们喜欢学校。'))
        self.assertTrue(any(r['target']=='你们喜欢学校。' for r in rows))
        self.assertFalse(any('你们们' in r['target'] for r in rows))

    def test_misaligned_slots_are_not_augmented(self):
        rows=aug.generate_variants(self.row('我 今天 去','我们现在去。'))
        self.assertFalse(any(r['transform']['kind'] in ['person','time'] for r in rows))

    def test_lexical_self_and_quantity_idioms_are_not_rewritten(self):
        self.assertFalse(any(r['transform']['kind']=='person' for r in aug.generate_variants(self.row('我 提升','自我提升。'))))
        for gloss,text in [('1 年 习惯','坚持一年半载就会习惯。'),('我 1 点 嫌弃 没有','我一点也不嫌弃。')]:
            self.assertFalse(any(r['transform']['kind']=='number' for r in aug.generate_variants(self.row(gloss,text))))

    def test_numeric_rate_definition_and_age_descriptors_are_not_edited(self):
        for gloss,text in [('租车 1 小时 多少','租车多少一小时？'),('白天 晚上 24 小时','白天和晚上总共是二十四小时。'),('中年 45 岁','中年时期，即45岁以后。')]:
            self.assertFalse(any(r['transform']['kind']=='number' for r in aug.generate_variants(self.row(gloss,text))))

    def test_time_edits_skip_completed_and_complex_contexts(self):
        for gloss,text in [('今天 老师 表扬 我','今天老师表扬了我！'),('今天 早上 堵车 我 迟到','今天早上堵车，所以我迟到了。'),
                           ('今天 起床 吃 早饭 没有','今天没有起床吃早饭。'),('今天 我 发现 下雪','今天我发现在下雪。')]:
            self.assertFalse(any(r['transform']['kind']=='time' for r in aug.generate_variants(self.row(gloss,text))))

    def test_negation_excludes_compounds_and_conditional_scope(self):
        for gloss,text in [('我 看到 你 打招呼','我看到你就打招呼。'),('你 想 学 手语','你想学手语可以去学校。'),('你 想 喝 茶','你想喝茶吗？')]:
            self.assertFalse(any(r['transform']['kind']=='negation' for r in aug.generate_variants(self.row(gloss,text))))

    def test_numeric_value_and_unit_are_aligned(self):
        rows=aug.generate_variants(self.row('他 4 岁','他四岁。'))
        changed=[r for r in rows if r['transform']['kind']=='number']
        self.assertTrue(any(r['gloss']=='他 5 岁' and r['target']=='他五岁。' for r in changed))
        self.assertTrue(all('岁' in r['target'] for r in changed))
        self.assertFalse(any(r['transform']['kind']=='number' for r in aug.generate_variants(self.row('第 1 进入','第一次进入。'))))

    def test_number_mismatch_and_multiple_numbers_are_skipped(self):
        for gloss,text in [('他 4 岁','他五岁。'),('我 4 点 5 分钟','我四点五分钟。')]:
            self.assertFalse(any(r['transform']['kind']=='number' for r in aug.generate_variants(self.row(gloss,text))))

    def test_clock_values_stay_valid_and_generic_one_is_not_a_quantity_seed(self):
        rows=aug.generate_variants(self.row('下午 5 点','下午五点。'))
        self.assertTrue(all(1<=int(r['transform']['new'])<=12 for r in rows if r['transform']['kind']=='number'))
        self.assertFalse(any(r['transform']['kind']=='number' for r in aug.generate_variants(self.row('签名 片子 是 1 个 人 标志','名片是一个人的标志。'))))

    def test_negation_skips_wh_questions_quantifier_scope_and_completed_actions(self):
        for gloss,text in [('你 买 什么','你买什么了？'),('我 买 1 条 裤子','我买一条裤子。'),('我 吃 饭','我吃过饭。')]:
            self.assertFalse(any(r['transform']['kind']=='negation' for r in aug.generate_variants(self.row(gloss,text))))

    def test_negation_changes_are_conservative_and_synchronized(self):
        rows=aug.generate_variants(self.row('我 不 喜欢 咖啡','我不喜欢咖啡。'))
        self.assertTrue(any(r['gloss']=='我 喜欢 咖啡' and r['target']=='我喜欢咖啡。' for r in rows))
        rows=aug.generate_variants(self.row('我 喜欢 咖啡','我喜欢咖啡。'))
        self.assertTrue(any(r['gloss']=='我 不 喜欢 咖啡' and r['target']=='我不喜欢咖啡。' for r in rows))
        for gloss,text in [('我 不 一直 上网','我不能一直上网。'),('我 不 喜欢','我不是不喜欢。')]:
            self.assertFalse(any(r['transform']['kind']=='negation' for r in aug.generate_variants(self.row(gloss,text))))

    def annotations(self):
        return {'a':dict(split='train',gloss='我 明天 去 学校',char='我 明 天 去 学 校 。'),
                'b':dict(split='train',gloss='我 明天 去 学校',char='我明天去学校。'),
                'v':dict(split='dev',gloss='他 来',char='他来。'),
                'x':dict(split='test',gloss='她 走',char='她走。')}

    def test_build_deduplicates_parents_pairs_and_is_deterministic(self):
        a=aug.build_augmented_pairs(self.annotations(),max_per_parent=4)
        self.assertEqual(a,aug.build_augmented_pairs(self.annotations(),max_per_parent=4))
        self.assertEqual(len(a),4)
        self.assertTrue(all(r['parent_id']=='a' for r in a))
        self.assertEqual(len({(r['gloss'],r['target']) for r in a}),len(a))

    def test_validation_rejects_heldout_parent_and_tampering(self):
        annotations=self.annotations();rows=aug.build_augmented_pairs(annotations)
        self.assertEqual(aug.validate_augmented_pairs(rows,annotations),rows)
        for field,value in [('parent_id','x'),('target','我五岁。'),('split','dev'),('gloss','凭空 造句')]:
            bad=copy.deepcopy(rows);bad[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):aug.validate_augmented_pairs(bad,annotations)
        with self.assertRaises(ValueError):aug.validate_augmented_pairs(rows+[rows[0]],annotations)

if __name__=='__main__':unittest.main()
