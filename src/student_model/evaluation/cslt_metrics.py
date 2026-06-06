#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
cslt_metrics.py
提供连续手语识别（CSLR）和联合翻译（SLT）的科学评估指标计算。
包含：
1. WER (Word Error Rate，词错误率) - 基于 Levenshtein 编辑距离
2. BLEU-4 (Bilingual Evaluation Understudy) - 包含 Corpus-level 和 Sentence-level 纯 Python 实现
3. ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation) - 基于 LCS (最长公共子序列) 的 F1 计算
"""

import math
from collections import Counter



def calculate_edit_distance(reference, hypothesis):
    """
    计算两个序列之间的 Levenshtein 编辑距离。
    """
    ref_len = len(reference)
    hyp_len = len(hypothesis)
    
    dp = [[0] * (hyp_len + 1) for _ in range(ref_len + 1)]
    for i in range(ref_len + 1):
        dp[i][0] = i
    for j in range(hyp_len + 1):
        dp[0][j] = j
        
    for i in range(1, ref_len + 1):
        for j in range(1, hyp_len + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                substitution = dp[i - 1][j - 1] + 1
                deletion = dp[i - 1][j] + 1
                insertion = dp[i][j - 1] + 1
                dp[i][j] = min(substitution, deletion, insertion)
                
    return dp[ref_len][hyp_len]


def calculate_wer(references, hypotheses):
    """
    计算数据集上的词错误率 (WER)。
    references: List[List[str/int]] - 真实文本列表的词/字符序列
    hypotheses: List[List[str/int]] - 预测文本列表的词/字符序列
    """
    assert len(references) == len(hypotheses), "真实文本与预测文本的样本数量必须相同"
    
    total_distance = 0
    total_words = 0
    
    for ref, hyp in zip(references, hypotheses):
        total_distance += calculate_edit_distance(ref, hyp)
        total_words += len(ref)
        
    if total_words == 0:
        return 0.0
        
    return (total_distance / total_words) * 100


def get_ngrams(segment, n):
    """
    提取一句话中所有的 n-gram 元组。
    """
    ngrams = []
    for i in range(len(segment) - n + 1):
        ngrams.append(tuple(segment[i:i + n]))
    return ngrams


def calculate_corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25)):
    """
    纯 Python 实现的 Corpus-level BLEU-4 指标计算，支持平滑处理和长度惩罚（BP）。
    references: List[List[str/int]] - 真实字/词序列列表
    hypotheses: List[List[str/int]] - 预测字/词序列列表
    """
    assert len(references) == len(hypotheses), "真实序列与预测序列的样本数不一致"
    
    clipped_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    total_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    
    total_r = 0  # 真实总词数
    total_c = 0  # 预测总词数
    
    for ref, hyp in zip(references, hypotheses):
        total_r += len(ref)
        total_c += len(hyp)
        
        # 1 到 4 元组精度统计
        for n in [1, 2, 3, 4]:
            hyp_ngrams = get_ngrams(hyp, n)
            ref_ngrams = get_ngrams(ref, n)
            
            hyp_counter = Counter(hyp_ngrams)
            ref_counter = Counter(ref_ngrams)
            
            # 频次克隆截断 (Clipping)
            clipped_count = sum(min(count, ref_counter[g]) for g, count in hyp_counter.items())
            
            clipped_counts[n] += clipped_count
            total_counts[n] += len(hyp_ngrams)
            
    # 计算精度的几何平均值，引入加一平滑机制
    p_n = []
    for n in [1, 2, 3, 4]:
        if total_counts[n] == 0:
            p_n.append(0.0)
        else:
            if clipped_counts[n] == 0:
                # 平滑处理：当分子为 0 时引入小偏置防止对数取无穷
                p_n.append(0.1 / total_counts[n])
            else:
                p_n.append(clipped_counts[n] / total_counts[n])
                
    # 计算长度惩罚项 (Brevity Penalty)
    if total_c == 0:
        bp = 0.0
    elif total_c > total_r:
        bp = 1.0
    else:
        bp = math.exp(1.0 - total_r / total_c)
        
    # 计算最终得分
    if all(p > 0 for p in p_n):
        weighted_log = sum(w * math.log(p) for w, p in zip(weights, p_n))
        score = bp * math.exp(weighted_log)
    else:
        score = 0.0
        
    return score * 100


def calculate_lcs(x, y):
    """
    计算两个序列的最长公共子序列（LCS）长度。
    """
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
        
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
                
    return dp[m][n]


def calculate_rouge_l_sentence(reference, hypothesis):
    """
    计算单句之间的 ROUGE-L F1 分数。
    """
    lcs_len = calculate_lcs(reference, hypothesis)
    if lcs_len == 0:
        return 0.0
        
    r_lcs = lcs_len / len(reference)
    p_lcs = lcs_len / len(hypothesis)
    
    # ROUGE-L F1 分数计算 (F-measure)
    f1 = (2 * r_lcs * p_lcs) / (r_lcs + p_lcs)
    return f1


def calculate_corpus_rouge_l(references, hypotheses):
    """
    计算整个语料库上的 ROUGE-L 平均值。
    references: List[List[str/int]]
    hypotheses: List[List[str/int]]
    """
    assert len(references) == len(hypotheses), "真实文本与预测文本的样本数量必须相同"
    if len(references) == 0:
        return 0.0
        
    scores = [calculate_rouge_l_sentence(r, h) for r, h in zip(references, hypotheses)]
    return (sum(scores) / len(scores)) * 100


if __name__ == '__main__':
    import sys
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

    print("=" * 60)
    print("正在自检 cslt_metrics.py 评估指标计算...")
    print("=" * 60)

    
    # 构造测试样例
    # 案例 1：完全一致
    ref1 = ["我", "想", "吃", "苹果"]
    hyp1 = ["我", "想", "吃", "苹果"]
    
    # 案例 2：插入/删除/替换错词
    ref2 = ["你", "喜欢", "什么", "颜色"]
    hyp2 = ["你", "最", "喜欢", "颜色", "啊"]  # 插入 '最' '啊'，删除 '什么'
    
    # 案例 3：完全错乱
    ref3 = ["今天", "天气", "很好"]
    hyp3 = ["学校", "跑步", "打球", "电影"]
    
    refs = [ref1, ref2, ref3]
    hyps = [hyp1, hyp2, hyp3]
    
    # 1. 验证编辑距离与 WER
    dist1 = calculate_edit_distance(ref1, hyp1)
    dist2 = calculate_edit_distance(ref2, hyp2)
    dist3 = calculate_edit_distance(ref3, hyp3)
    
    print(f"Levenshtein 距离自检:")
    print(f"  - 完全相同案例 (预期: 0): {dist1}")
    print(f"  - 混合偏差案例 (预期: 3): {dist2} (删除 '什么', 插入 '最' 和 '啊')")
    print(f"  - 全错案例 (预期: 4): {dist3}")
    
    wer = calculate_wer(refs, hyps)
    print(f"  - 数据集整体 WER (参考总长度: 11): {wer:.4f}%")
    assert abs(wer - (7 / 11 * 100)) < 1e-4, "WER 计算有误"
    
    # 2. 验证 BLEU-4
    bleu = calculate_corpus_bleu(refs, hyps)
    print(f"BLEU-4 自检:")
    print(f"  - 整体 Corpus BLEU-4 分数: {bleu:.4f}")
    
    # 3. 验证 ROUGE-L
    rouge_sentence1 = calculate_rouge_l_sentence(ref1, hyp1)
    rouge_sentence2 = calculate_rouge_l_sentence(ref2, hyp2)
    rouge_sentence3 = calculate_rouge_l_sentence(ref3, hyp3)
    
    print(f"ROUGE-L 自检:")
    print(f"  - 单句 1 F1 (预期: 1.0): {rouge_sentence1}")
    print(f"  - 单句 2 F1 (LCS = ['你', '喜欢', '颜色'], 长度 3. 预期: 2 * (3/4) * (3/5) / (3/4 + 3/5) = 2/3 = 0.6667): {rouge_sentence2:.4f}")
    print(f"  - 单句 3 F1 (LCS = [], 预期: 0.0): {rouge_sentence3}")
    
    corpus_rouge = calculate_corpus_rouge_l(refs, hyps)
    print(f"  - 整体 Corpus ROUGE-L 平均值: {corpus_rouge:.4f}%")
    expected_rouge = ((1.0 + 2/3 + 0.0) / 3) * 100
    assert abs(corpus_rouge - expected_rouge) < 1e-4, "ROUGE-L 计算有误"
    
    print("\ncslt_metrics.py 评估指标库全部自检通过！")
    print("=" * 60)
