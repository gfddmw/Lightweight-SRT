# Stage D7 单模型 WER 冲刺 32.0%~32.8% 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在**完全不改动手机端 MediaPipe 77 点前端输入契约**（`[1, 3, T, 77, 1]`）且保持端侧实时推理预算（FP16 识别主模型 ≤50 MiB，vivo S50 单句识别 ≤430 ms）的前提下，将可部署单模型在 CSL-Daily Blind Test（1,176 句 / 9,002 词）上的 WER 从当前 D5 的 **34.08%**（Dev **35.45%**）推进至 **32.0% ~ 32.8%**（对应 Dev 选模目标 **33.4% ~ 34.1%**）。

**Architecture:** 分两阶段正交推进并严格隔离纯声学收益与端侧语言重排收益：(1) **零重训端侧提点层**——同训练轨迹晚期 Checkpoint Soup + 全量 Train BN 精确重校准，并将 `word_bonus`、Top-16 N-best MBR 解码及轻量化 `NeuralGlossLM`（INT8/FP16 ONNX，≤4.8 MiB）合入 Android 解码器；(2) **Stage D7 单模重训层**——构建跨模态三源融合教师缓存（`D6 六模型同源 MediaPipe 集成 + MSKA Fused HRNet + SlowFastSign RGB`），配合 `ConformerV2`（一维裁剪相对位置偏置 + `k=5/13` 双尺度深度卷积 + 门控部位调制）、训练期双向辅助 Attention Decoder（导出时自动剪除）、词频平滑逆加权 `LocalGloss` 以及带 KD 掩码保护的跨句拼接增强（`SkeletonConcatAugment`），定向压缩当前 `31.15 pp` 泛化鸿沟与中低频词/长句错词率。

**Tech Stack:** PyTorch (AMP FP16, CTC/Attention/KD), ONNX / ONNX Runtime (`opset=17`, FP16/INT8), Kotlin + ONNX Runtime Mobile (Android), `pytest`, Gradle Unit/Instrumented Tests.

---

## 0. 误差预算与硬性护栏（立项契约）

| 指标维度 | 当前基线 (Stage D5) | Stage D7 阶段门槛 (Dev 1,077句) | Stage D7 终局目标 (冻结 Test 1,176句) |
|---|---|---|---|
| 纯声学单模型 WER | Dev `35.45%` (2,897错) / Test `34.08%` (3,068错) | Dev **≤ 34.15%**（净减 ≥106 错） | Test **≤ 32.80%**（≤2,952 错） |
| 单声学模型 + 端侧轻量 Gloss LM (MBR) | 未上端侧（桌面仅集成用） | Dev 嵌套 OOF **≤ 33.55%** | Test **32.00% ~ 32.50%**（2,880~2,925 错） |
| 主识别模型体积 (ONNX FP16) | `47.19 MiB` | `≤ 50.0 MiB` | `≤ 50.0 MiB` |
| 端侧 Gloss LM 体积 (ONNX INT8/FP16) | — | `≤ 4.8 MiB` | `≤ 4.8 MiB` |
| vivo S50 4线程特征识别耗时 | 均值 `341~405 ms` | 均值 `≤ 430 ms`（LM 重排增量 `≤ 10 ms`） | 均值 `≤ 430 ms` |

> **零泄漏铁律**：
> 1. 所有教师融合权重、词频统计表 $n_c$、训练超参均仅允许读取 `train`（18,401 句）与 `dev`（1,077 句）；解码超参（`temperature`, `blank_bias`, `word_bonus`, `lm_weight`, `posterior_scale`）必须在 Dev 上采用 **Strict Nested 2-Fold OOF** 拟合与评估。
> 2. `test`（1,176 句）在 Task 1–5 全程禁止读取；仅在 Task 6 所有 Dev 门槛与端侧对齐门通过并冻结配置后执行**唯一一次盲测**。

---

## 1. 文件变更总览（File Structure）

- **新增文件**：
  - `src/student_model/tools/trajectory_soup.py`：同训练轨迹内贪心/等权 Checkpoint Soup 与全量 Train BN 统计量重算工具（拒绝跨随机初始化种子的未对齐层混合）。
  - `scripts/evaluation/run_trajectory_soup.py`：对现有 D5（立即可测）及后续 D7 执行同轨迹嵌套 OOF Soup 验证 CLI。
  - `scripts/deploy/export_neural_gloss_lm_onnx.py`：将 `NeuralGlossLM` 导出为动态 batch/seq 的 ONNX FP16 与 INT8（含 FP16 词表压缩），并与 PyTorch Eager 对齐验证。
  - `android/app/src/main/java/com/example/srt_app/ml/OnnxNeuralGlossLmBackend.kt`：Android 端轻量 Gloss LM 批量打分与 N-best MBR 重排器。
  - `src/student_model/architecture/aux_gloss_decoder.py`：训练期专用的 2 层双向（L2R + R2L）交叉注意力 Gloss Decoder（导出 ONNX 时完全不进入计算图）。
  - `src/common/transforms/cslt_concat_augment.py`：跨句平滑过渡拼接增强器（含 `is_concatenated` 样本级标记，自动屏蔽拼接样本上的离线帧级/序列级教师缓存损失）。
  - `scripts/feature_extraction/build_omni_teacher_cache.py`：离线融合 `D6 六模型同源集成 + MSKA Fused + SlowFastSign RGB` 的 Train+Dev 帧级后验缓存与 Train `schema_version=2` N-best 序列缓存。
  - `scripts/train/run_stage_d7_queue.py`：无人值守可断点续跑的 Stage D7 预检 → 训练 → 同轨 Soup → 嵌套 OOF 评估 → ONNX 导出 → 冻结盲测编排器。
  - 测试套件：`tests/test_trajectory_soup.py`、`tests/test_neural_gloss_lm_onnx.py`、`tests/test_conformer_v2_and_aux_aed.py`、`tests/test_local_gloss_freq_and_concat.py`、`tests/test_omni_teacher_cache.py`。
- **修改文件**：
  - `android/app/src/main/java/com/example/srt_app/ml/CtcPrefixBeamDecoder.kt`：支持配置 `nbestSize`（默认保留 Top-16）与 `wordBonus`，供 MBR 与端侧 LM 重打分使用。
  - `src/student_model/architecture/cslt_model.py`：新增 `sequence_head="conformer_v2"`（一维裁剪相对位置偏置 + `k=5, 13` 双分支深度卷积）及 `holistic_context_head="geom_asym_gated"`（门控通道调制）。
  - `src/student_model/architecture/local_gloss_classification.py`：新增基于 Train 词频表的平滑逆频率加权 `class_weights`。
  - `src/common/sequence_kd_cache.py` & `src/common/teacher_cache.py`：向后兼容扩展 `schema_version=2` / `family="omni-ensemble-kd"` 校验门禁（保留 `schema_version=1` 原全部测试不变）。
  - `src/student_model/train_cslt.py` & `scripts/deploy/export_for_android.py` & `scripts/deploy/export_onnx_models.py`：接入 `conformer_v2`、`geom_asym_gated`、`--aux_aed_weight`、`--local_gloss_freq_power`、`--concat_augment_probability` 及参数化 `--d5-checkpoint` 导出。

---

## 2. 分步实施任务（Bite-Sized TDD Tasks）

### Task 1: 同训练轨迹晚期 Checkpoint Soup + BN 重校准（免重训立即可测）

**Files:**
- Create: `src/student_model/tools/trajectory_soup.py`
- Create: `scripts/evaluation/run_trajectory_soup.py`
- Test: `tests/test_trajectory_soup.py`

- [ ] **Step 1: 编写失败单测（验证同轨迹来源血统校验、浮点参数精确加权及 BN 刷新）**

```python
# tests/test_trajectory_soup.py
import torch
import torch.nn as nn
import pytest
from src.student_model.tools.trajectory_soup import blend_trajectory_state_dicts, verify_same_trajectory


class TinyBNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 4, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x):
        return self.bn(self.conv(x))


def test_verify_same_trajectory_rejects_different_seed_or_arch():
    ck_a = {"run_metadata": {"seed": 123, "sequence_head": "transformer", "seq_layers": 3}}
    ck_b = {"run_metadata": {"seed": 42, "sequence_head": "transformer", "seq_layers": 3}}
    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory([ck_a, ck_b])


def test_blend_trajectory_state_dicts_averages_ema_weights_precisely():
    m1, m2 = TinyBNNet(), TinyBNNet()
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)
    blended = blend_trajectory_state_dicts([m1.state_dict(), m2.state_dict()], weights=[0.25, 0.75])
    assert torch.allclose(blended["conv.weight"], torch.full_like(blended["conv.weight"], 2.5))
```

- [ ] **Step 2: 运行单测确认失败**

Run: `& E:\python\python.exe -m pytest tests/test_trajectory_soup.py -q`
Expected: `FAIL` with `ModuleNotFoundError: No module named 'src.student_model.tools.trajectory_soup'`

- [ ] **Step 3: 实现 `trajectory_soup.py` 与 `run_trajectory_soup.py`**

```python
# src/student_model/tools/trajectory_soup.py
from __future__ import annotations
from typing import Sequence
import torch


def verify_same_trajectory(checkpoints: Sequence[dict]) -> None:
    if len(checkpoints) < 2:
        raise ValueError("Need at least 2 checkpoints to build a trajectory soup")
    ref = checkpoints[0].get("run_metadata", {})
    keys = ("seed", "skeleton_layout", "encoder_arch", "sequence_head", "seq_layers", "holistic_context_head")
    ref_sig = tuple(ref.get(k) for k in keys)
    for ck in checkpoints[1:]:
        meta = ck.get("run_metadata", {})
        if tuple(meta.get(k) for k in keys) != ref_sig:
            raise ValueError("All checkpoints must originate from the same training trajectory and architecture")


def extract_eval_state_dict(ckpt: dict) -> dict[str, torch.Tensor]:
    ema = ckpt.get("ema_state_dict")
    if isinstance(ema, dict) and "module_state_dict" in ema:
        raw = ema["module_state_dict"]
    else:
        raw = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    return {k.removeprefix("module."): v.detach().cpu() for k, v in raw.items()}


def blend_trajectory_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    n = len(state_dicts)
    ws = [1.0 / n] * n if weights is None else [float(w) for w in weights]
    total_w = sum(ws)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    ws = [w / total_w for w in ws]
    ref_keys = set(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        if set(sd.keys()) != ref_keys:
            raise ValueError("State dict keys mismatch in trajectory soup")
    out: dict[str, torch.Tensor] = {}
    for k in state_dicts[0]:
        t0 = state_dicts[0][k]
        if torch.is_floating_point(t0):
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for sd, w in zip(state_dicts, ws):
                acc.add_(sd[k].float(), alpha=w)
            out[k] = acc.to(dtype=t0.dtype)
        else:
            out[k] = state_dicts[-1][k].clone()
    return out
```

并在 `scripts/evaluation/run_trajectory_soup.py` 中读取指定训练目录下按 Dev WER 排名前 $K=5$ 的晚期 epoch（例如 D5 的 `epoch_10, 12, 13, 14, 16`），合并后调用 `src/student_model/bn_recalibration.py` 在 Train 上重估 BN 缓冲，使用 2-Fold Dev OOF 比较单最佳检查点与同轨 Soup。

- [ ] **Step 4: 运行测试并在现有 D5 上验证同轨 Soup**

Run:
```powershell
& E:\python\python.exe -m pytest tests/test_trajectory_soup.py -q
& E:\python\python.exe -u -X utf8 scripts/evaluation/run_trajectory_soup.py `
  --work-dir work_dir/CSL/stage_d5_conformer3_e0init_seed123_20261128_d5_lowram `
  --top-k 5 `
  --output-dir output/stage_d7_p1_d5_trajectory_soup
```
Expected: `pytest` 全绿；输出 `output/stage_d7_p1_d5_trajectory_soup/soup_summary.json` 记录完整 Dev 1,077 句对比。

- [ ] **Step 5: 提交代码**

```powershell
git add src/student_model/tools/trajectory_soup.py scripts/evaluation/run_trajectory_soup.py tests/test_trajectory_soup.py
git commit -m "feat(cslt): add same-trajectory checkpoint soup with BN recalibration"
```

---

### Task 2: 导出端侧轻量 `NeuralGlossLM` ONNX 并合入 Android N-best MBR 解码器

**Files:**
- Create: `scripts/deploy/export_neural_gloss_lm_onnx.py`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/CtcPrefixBeamDecoder.kt:6-35,215-237`
- Create: `android/app/src/main/java/com/example/srt_app/ml/OnnxNeuralGlossLmBackend.kt`
- Test: `tests/test_neural_gloss_lm_onnx.py`
- Test: `android/app/src/test/java/com/example/srt_app/ml/CtcPrefixBeamDecoderMbrTest.kt`

- [ ] **Step 1: 编写 ONNX 导出与 N-best 重排对齐单测**

```python
# tests/test_neural_gloss_lm_onnx.py
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from src.student_model.evaluation.neural_gloss_lm import NeuralGlossLM
from scripts.deploy.export_neural_gloss_lm_onnx import export_gloss_lm_to_onnx, ort_score_sequences


def test_gloss_lm_onnx_fp16_matches_pytorch_sequence_scores(tmp_path: Path):
    lm = NeuralGlossLM(vocab_size=64, d_model=32, nhead=4, num_layers=2, dim_feedforward=64).eval()
    ckpt_path = tmp_path / "tiny_lm.pt"
    torch.save({
        "model_state_dict": lm.state_dict(),
        "config": {"vocab_size": 64, "d_model": 32, "nhead": 4, "num_layers": 2, "dim_feedforward": 64, "dropout": 0.1, "max_len": 32},
    }, ckpt_path)
    manifest = export_gloss_lm_to_onnx(ckpt_path, tmp_path)
    sess = ort.InferenceSession(str(tmp_path / manifest["fp16_asset"]), providers=["CPUExecutionProvider"])
    seqs = [[4, 9, 15], [7, 12, 19, 25, 31], [5]]
    ref_scores = lm.score_sequences(seqs, torch.device("cpu"))
    got_scores = ort_score_sequences(sess, seqs, bos_id=64, eos_id=65, pad_id=0)
    assert np.allclose(ref_scores, got_scores, atol=2e-2)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `& E:\python\python.exe -m pytest tests/test_neural_gloss_lm_onnx.py -q`
Expected: `FAIL` with `ModuleNotFoundError: No module named 'scripts.deploy.export_neural_gloss_lm_onnx'`

- [ ] **Step 3: 实现 `export_neural_gloss_lm_onnx.py`（显式无掩码导出兼容 ONNX Mobile）与 Kotlin 端 MBR 解码**

注意：`nn.TransformerEncoder` 默认的 `src_key_padding_mask` 在部分 ONNX Runtime Mobile 版本中会触发算子融合分支问题；导出包装器应显式将 `causal_mask [L, L]` 与 `pad_mask [B, 1, 1, L]` 相加为浮点加性偏置矩阵 `[B, 1, L, L]`，保证 `opset=17` 纯基础算子导出：

```python
# scripts/deploy/export_neural_gloss_lm_onnx.py 核心包装器
class OnnxCausalGlossLMWrapper(nn.Module):
    def __init__(self, lm: NeuralGlossLM):
        super().__init__()
        self.lm = lm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, L] int64 -> log_probs: [B, L, V+2] float32
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.lm.token_emb(input_ids) * math.sqrt(self.lm.d_model) + self.lm.pos_emb(pos)
        idx = torch.arange(seq_len, device=input_ids.device)
        causal_invalid = idx.unsqueeze(0) > idx.unsqueeze(1)  # [L, L] upper triangle
        pad_invalid = input_ids.eq(self.lm.pad_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        combined_invalid = causal_invalid.unsqueeze(0).unsqueeze(0) | pad_invalid  # [B, 1, L, L]
        attn_bias = torch.zeros((bsz, self.lm.blocks.layers[0].self_attn.num_heads, seq_len, seq_len),
                                dtype=h.dtype, device=h.device)
        attn_bias = attn_bias.masked_fill(combined_invalid, -1e9)
        attn_mask_3d = attn_bias.reshape(bsz * self.lm.blocks.layers[0].self_attn.num_heads, seq_len, seq_len)
        for layer in self.lm.blocks.layers:
            h = layer(h, src_mask=attn_mask_3d)
        logits = self.lm.lm_head(self.lm.final_norm(h))
        return F.log_softmax(logits.float(), dim=-1)
```

同时在 `CtcPrefixBeamDecoder.kt` 中：
1. 在 `CtcDecoderConfig` 增加 `val nbestSize: Int = 16`、`val wordBonus: Float = 0.0f`（保持默认兼容现有调用）；
2. 将 `topAltCount = minOf(config.nbestSize, activeBeams.size)`，并在 `OnnxNeuralGlossLmBackend.kt` 中实现与 Python `rescore_nbest_mbr` 逐位一致的 `[N, L]` 批量 `OrtSession.run` + `N×N` Levenshtein MBR 重排。

- [ ] **Step 4: 导出真实 `best_neural_gloss_lm.pt`，验证单模 D5 + 端侧 LM 的嵌套 OOF 收益与 Gradle 单测**

Run:
```powershell
& E:\python\python.exe -m pytest tests/test_neural_gloss_lm_onnx.py -q
& E:\python\python.exe -u -X utf8 scripts/deploy/export_neural_gloss_lm_onnx.py `
  --checkpoint work_dir/CSL/stage_d1_neural_gloss_lm_20261127_lowram/best_neural_gloss_lm.pt `
  --output-dir output/stage_d7_p1_gloss_lm_onnx
Push-Location android; gradle :app:testThreeTasksDebugUnitTest --tests com.example.srt_app.ml.CtcPrefixBeamDecoderMbrTest --console=plain; Pop-Location
```
Expected: `gloss_lm_fp16.onnx` 体积 `< 5.0 MiB`，桌面 4 线程 `N=16` 批量打分耗时 `< 3 ms`，Kotlin MBR 与 Python MBR 结果 `100%` 一致。

- [ ] **Step 5: 提交代码**

```powershell
git add scripts/deploy/export_neural_gloss_lm_onnx.py android/app/src/main/java/com/example/srt_app/ml/CtcPrefixBeamDecoder.kt android/app/src/main/java/com/example/srt_app/ml/OnnxNeuralGlossLmBackend.kt tests/test_neural_gloss_lm_onnx.py android/app/src/test/java/com/example/srt_app/ml/CtcPrefixBeamDecoderMbrTest.kt
git commit -m "feat(deploy): export NeuralGlossLM to ONNX FP16 and add Android N-best MBR rescoring"
```

---

### Task 3: 升级 `ConformerV2`（相对位置偏置 + 双尺度卷积 + 门控部位调制）与训练期辅助 Attention Decoder

**Files:**
- Modify: `src/student_model/architecture/cslt_model.py:199-676`
- Create: `src/student_model/architecture/aux_gloss_decoder.py`
- Modify: `scripts/deploy/export_for_android.py`
- Test: `tests/test_conformer_v2_and_aux_aed.py`

- [ ] **Step 1: 编写失败单测（验证变长 Padding 严格隔离、ONNX Opset-17 动态帧长导出、以及辅助解码器在导出后被彻底剪除）**

```python
# tests/test_conformer_v2_and_aux_aed.py
import torch
from src.student_model.architecture.cslt_model import TransformerV2SequenceContextHead
from src.student_model.architecture.aux_gloss_decoder import BiDirectionalGlossAttentionDecoder


def test_conformer_v2_padding_invariance_and_shape():
    head = TransformerV2SequenceContextHead(in_channels=128, hidden=64, num_layers=2, dropout=0.0, max_rel_pos=16).eval()
    x_short = torch.randn(1, 20, 128)
    x_padded = torch.cat([x_short, torch.randn(1, 12, 128) * 50.0], dim=1)
    with torch.no_grad():
        y_short = head(x_short, lengths=torch.tensor([20]))
        y_padded = head(x_padded, lengths=torch.tensor([20]))[:, :20]
    assert torch.allclose(y_short, y_padded, atol=1e-5)


def test_bidirectional_aux_decoder_computes_finite_loss_and_grad():
    dec = BiDirectionalGlossAttentionDecoder(d_model=128, vocab_size=2005, nhead=4, num_layers=2)
    memory = torch.randn(2, 18, 128, requires_grad=True)
    mem_lens = torch.tensor([18, 14])
    gloss_ids = torch.tensor([[5, 12, 33, 0], [8, 19, 0, 0]])
    gloss_lens = torch.tensor([3, 2])
    loss = dec.compute_loss(memory, mem_lens, gloss_ids, gloss_lens)
    loss.backward()
    assert torch.isfinite(loss).item()
    assert memory.grad is not None and torch.isfinite(memory.grad).all().item()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `& E:\python\python.exe -m pytest tests/test_conformer_v2_and_aux_aed.py -q`
Expected: `FAIL` with `ImportError`

- [ ] **Step 3: 实现 `ConformerV2Block`、`GatedHolisticContextHead` 与 `BiDirectionalGlossAttentionDecoder`**

1. **`ConformerV2Block`（`src/student_model/architecture/cslt_model.py`）**：
   - 在自注意力分数中加入可学习的一维裁剪相对位置偏置表 `self.rel_pos_emb = nn.Embedding(2 * max_rel_pos + 1, num_heads)`（默认 `max_rel_pos=32`，用 `pos = torch.arange(steps, device=x.device)` 计算 `(pos[:, None] - pos[None, :]).clamp(-max_rel, max_rel) + max_rel`，仅使用 `Range + Sub + Clip + Gather` 四个 ONNX 原生算子，支持任意输入帧长 `T`）；
   - 将局部卷积分支升级为同维度的双感受野深度可分离卷积 `conv_dw_short (k=5)` + `conv_dw_long (k=13)` 平均融合（每次卷积前后均乘以 `valid_mask` 确保严格零补齐隔离）。
2. **`GatedHolisticContextHead`（`holistic_context_head="geom_asym_gated"`）**：
   - 保留 `HolisticContextHead` 原有 286 维几何特征与左右手不对称特征，额外输出零初始化门控 `gate = torch.tanh(self.gate_proj(fused))` 与偏置 `shift = self.out_proj(fused)`，以 `adapted_feat = adapted_feat * (1.0 + gate) + shift` 注入手部表征（初始化时 `gate=0, shift=0`，100% 保持预训练起点输出一致）。
3. **`BiDirectionalGlossAttentionDecoder`（`src/student_model/architecture/aux_gloss_decoder.py`）**：
   - 挂在 `MultiTaskLoss` 内（与 `LocalGlossClassification` 相同，**归属训练准则模块而非 `CSLTModel` 主干**！），输入 `seq_feat [B, T_out, 512]` 与 `student_lengths`，使用 2 层 Transformer Cross-Attention 同时训练 `L2R (0.7)` 与 `R2L (0.3)` 标签平滑（`0.1`）交叉熵，按 `total_gt_tokens` 归一化。因为参数属于 `loss_function`，`CslDailyAndroidWrapper` 导出时天然零残留！

- [ ] **Step 4: 运行测试并验证 ONNX FP16 动态帧长导出与体积**

Run: `& E:\python\python.exe -m pytest tests/test_conformer_v2_and_aux_aed.py -q`
Expected: `PASS`，且在 `[16, 64, 96, 208]` 四种动态帧长下 ONNX FP16 输出有限、无静态形状固化警告，完整模型 FP16 体积 `< 49.5 MiB`。

- [ ] **Step 5: 提交代码**

```powershell
git add src/student_model/architecture/cslt_model.py src/student_model/architecture/aux_gloss_decoder.py scripts/deploy/export_for_android.py tests/test_conformer_v2_and_aux_aed.py
git commit -m "feat(arch): add ConformerV2 relative-pos multiscale head, gated context, and training-only bi-AED"
```

---

### Task 4: 词频平衡 `LocalGloss` 损失 + 带 KD 安全掩码的跨句平滑拼接增强

**Files:**
- Modify: `src/student_model/architecture/local_gloss_classification.py:31-157`
- Create: `src/common/transforms/cslt_concat_augment.py`
- Modify: `src/student_model/architecture/logit_loss.py`
- Modify: `src/student_model/train_cslt.py`
- Test: `tests/test_local_gloss_freq_and_concat.py`

- [ ] **Step 1: 编写失败单测（验证低频词梯度放大上限裁剪，以及跨句拼接样本自动屏蔽教师缓存 KD 但保留 GT CTC / LocalGloss / AED）**

```python
# tests/test_local_gloss_freq_and_concat.py
import torch
from src.student_model.architecture.local_gloss_classification import (
    LocalGlossClassification,
    build_smoothed_inverse_freq_weights,
)
from src.common.transforms.cslt_concat_augment import concat_skeleton_pair_smooth


def test_smoothed_inverse_freq_weights_boosts_rare_and_clips_extremes():
    counts = {4: 1000, 5: 25, 6: 1}
    w = build_smoothed_inverse_freq_weights(counts, num_classes=10, blank_id=9, power=0.35, min_w=0.5, max_w=3.0)
    assert w[5] > w[4] * 1.8
    assert w[6] <= 3.0 + 1e-6
    assert w[9] == 0.0


def test_concat_skeleton_pair_smooth_inserts_linear_bridge_and_merges_glosses():
    sk_a = torch.zeros((40, 77, 3), dtype=torch.float32)
    sk_b = torch.ones((36, 77, 3), dtype=torch.float32)
    merged_sk, merged_gloss = concat_skeleton_pair_smooth(sk_a, [10, 11], sk_b, [22, 23, 24], bridge_frames=4)
    assert merged_sk.shape == (80, 77, 3)
    assert merged_gloss == [10, 11, 22, 23, 24]
    # Bridge frames (40..43) must linearly interpolate strictly between 0 and 1
    assert torch.all((merged_sk[40:44] > 0.0) & (merged_sk[40:44] < 1.0))
```

- [ ] **Step 2: 运行测试确认失败**

Run: `& E:\python\python.exe -m pytest tests/test_local_gloss_freq_and_concat.py -q`
Expected: `FAIL`

- [ ] **Step 3: 实现词频平衡权重与跨句平滑拼接器**

1. **`build_smoothed_inverse_freq_weights`（`local_gloss_classification.py`）**：
   - 仅统计 `global_index.json` 中 `subset == "train"` 的词频 $n_c$，以非零词频中位数 $N_{\text{med}}$ 为锚点计算 $w_c = \text{clip}((N_{\text{med}} / \max(n_c, 1))^{0.35}, 0.5, 3.0)$，传入 `F.cross_entropy(..., weight=self.class_weights, reduction="sum")`；
2. **`concat_skeleton_pair_smooth` 与批次级混合器（`cslt_concat_augment.py`）**：
   - 以 `--concat_augment_probability 0.20` 在训练集内部随机挑选满足 `T_a + T_b + 4 <= 320` 的配对样本，插入 `4` 帧线性过渡帧并重新计算 `joint / bone / motion` 三流，合并 `gloss_ids`（直接合成 `8~16` 词的长句与跨句新词二元共现！）；
   - 给该条拼接样本打上 `kd_valid_mask[b] = False`：在 `MultiTaskLoss` / `NBestCTCKDLoss` / `feat_kd` 中仅对 `kd_valid_mask == True` 的原句计算离线教师缓存损失，而对全部样本（含拼接长句）正常计算 `GT CTC + Conv CTC + Bi-AED + Freq-Balanced LocalGloss + VA Self-Distill`！若一个 microbatch 内恰巧全为拼接样本，离线 KD 项安全返回零张量 `student_logits[:0].sum() * 0.0`，绝不产生 NaN 或形状冲突。

- [ ] **Step 4: 运行单测与回归测试**

Run: `& E:\python\python.exe -m pytest tests/test_local_gloss_freq_and_concat.py tests/test_cslt_padding_probe.py -q`
Expected: 全部 `PASS`。

- [ ] **Step 5: 提交代码**

```powershell
git add src/student_model/architecture/local_gloss_classification.py src/common/transforms/cslt_concat_augment.py src/student_model/architecture/logit_loss.py src/student_model/train_cslt.py tests/test_local_gloss_freq_and_concat.py
git commit -m "feat(train): add rare-word balanced local gloss loss and KD-safe cross-sentence concat augmentation"
```

---

### Task 5: 构建离线跨模态三源融合教师缓存（`D6 同源集成 + MSKA Fused + SlowFastSign RGB`）

**Files:**
- Modify: `src/common/teacher_cache.py`
- Modify: `src/common/sequence_kd_cache.py`
- Create: `scripts/feature_extraction/build_omni_teacher_cache.py`
- Test: `tests/test_omni_teacher_cache.py`

- [ ] **Step 1: 编写失败单测（验证多源帧长自动对齐、log-prob 温度融合、以及 `schema_version=2` 序列缓存门禁校验）**

```python
# tests/test_omni_teacher_cache.py
import numpy as np
import torch
from scripts.feature_extraction.build_omni_teacher_cache import fuse_multi_teacher_frame_logprobs


def test_fuse_multi_teacher_frame_logprobs_aligns_off_by_one_and_normalizes():
    # Student target length = 25; SlowFastSign happens to have 26 frames
    d6_logits = np.random.randn(25, 2005).astype(np.float32)
    mska_logits = np.random.randn(25, 2005).astype(np.float32)
    sfs_logits = np.random.randn(26, 2005).astype(np.float32)
    fused = fuse_multi_teacher_frame_logprobs(
        target_len=25,
        sources=[(d6_logits, 1.0, 0.40), (mska_logits, 1.5, 0.30), (sfs_logits, 1.5, 0.30)],
    )
    assert fused.shape == (25, 2005)
    assert np.isfinite(fused).all()
    # Output is log-probabilities: exp().sum(-1) == 1
    probs = torch.from_numpy(fused).float().exp().sum(dim=-1)
    assert torch.allclose(probs, torch.ones(25), atol=1e-4)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `& E:\python\python.exe -m pytest tests/test_omni_teacher_cache.py -q`
Expected: `FAIL`

- [ ] **Step 3: 扩展缓存校验契约并实现 `build_omni_teacher_cache.py`**

1. 在 `src/common/teacher_cache.py` 与 `src/common/sequence_kd_cache.py` 中新增对 `teacher.family == "omni-ensemble-kd"` 与 `schema_version == 2` 的严格溯源哈希校验（校验全部上游源缓存 `mska_teacher_all_fp32_rawlen/fused`、`slowfastsign_video_all_fp16` 及 6 个 D6 学生 checkpoint 的 SHA-256，**仅覆盖 `train` 18,401 + `dev` 1,077，绝不读取 `test` 1,176**，保持原有 `schema_version == 1` 测试 100% 不变）；
2. 在 `scripts/feature_extraction/build_omni_teacher_cache.py` 中：
   - 先在 Dev-1077（2-Fold OOF）验证融合权重 `(w_d6=0.40, w_mska=0.30, w_sfs=0.30)`：预期融合教师 Dev WER `< 25.0%`（显著优于 MSKA 单教师 `28.07%` 与 SlowFastSign 单教师 `25.77%`），并把融合帧峰值拉回 MediaPipe 可观测位置；
   - 为 `train` (18,401) + `dev` (1,077) 写出不可变缓存 `processed/csl_daily/omni_teacher_d7_fp16`（`logits/<id>.npy` FP16 `[ceil(T/4), 2005]`，`features/<id>.npy` FP16 `[ceil(T/4), 768]` 由 L2 归一化的 MSKA `512d` + SlowFastSign PCA/截断或线性白化特征组成，或直接拼接为 `1536d` 供 `feat_kd_proj(512 -> 1536)` 蒸馏），生成通过 `quality_gate.json` 的门禁记录；
   - 同时对 `train` (18,401) 运行 `make_sequence_record(..., beam_width=8, nbest_size=8)` 生成 `processed/csl_daily/omni_sequence_train_d7/sequence_cache.json`。

- [ ] **Step 4: 运行单测并生成完整 Omni-Teacher 缓存（带 `--smoke` 先跑 16 条快速验收，再跑全量）**

Run:
```powershell
& E:\python\python.exe -m pytest tests/test_omni_teacher_cache.py -q
& E:\python\python.exe -u -X utf8 scripts/feature_extraction/build_omni_teacher_cache.py `
  --output-cache-root processed/csl_daily/omni_teacher_d7_smoke `
  --output-seq-dir processed/csl_daily/omni_sequence_d7_smoke `
  --smoke
& E:\python\python.exe -u -X utf8 scripts/feature_extraction/build_omni_teacher_cache.py `
  --output-cache-root processed/csl_daily/omni_teacher_d7_fp16 `
  --output-seq-dir processed/csl_daily/omni_sequence_train_d7
```
Expected: `quality_gate.json` 显示 `passed: true, training_eligible: true`，Dev-1077 融合教师 WER `< 25.0%`，零时间步错位（`time_alignment_mismatches: 0`）。

- [ ] **Step 5: 提交代码**

```powershell
git add src/common/teacher_cache.py src/common/sequence_kd_cache.py scripts/feature_extraction/build_omni_teacher_cache.py tests/test_omni_teacher_cache.py
git commit -m "feat(kd): add multi-modal Omni-Teacher (D6+MSKA+SlowFastSign) cache builder and v2 schema gate"
```

---

### Task 6: Stage D7 训练编排、严格门禁选模、ONNX FP16 导出与唯一一次盲测交付

**Files:**
- Create: `scripts/train/run_stage_d7_queue.py`
- Modify: `scripts/deploy/export_onnx_models.py`
- Modify: `scripts/deploy/csl_daily_contract.py`

- [ ] **Step 1: 编写支持 `--smoke` 与 `--resume` 的 `run_stage_d7_queue.py` 并扩展 `export_onnx_models.py --recognizer-checkpoint`**

核心训练配方（`build_stage_d7_cmd`，单模型部署参数约 **31.2M**，导出 FP16 ONNX **~47.9 MiB**）：
- 主干初始化：`--load_hand42_model_checkpoint work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt`（或加载 D5 编码器+适配器热启动对照）
- 结构：`--skeleton_layout holistic77 --holistic_context_head geom_asym_gated --sequence_head conformer_v2 --seq_hidden 256 --seq_layers 3 --seq_dropout 0.25`
- 多任务与三源蒸馏：
  - `--kd_type ctc_sequence --sequence_kd_cache processed/csl_daily/omni_sequence_train_d7/sequence_cache.json --fused_kd_weight 0.35`
  - `--teacher_cache_root processed/csl_daily/omni_teacher_d7_fp16 --hybrid_window_kd_weight 0.25 --kd_window_radius 1`
  - `--feat_kd_cache_root processed/csl_daily/omni_teacher_d7_fp16 --feat_kd_weight 0.45 --teacher_feature_dim 1536`
  - `--aux_aed_weight 0.20`（训练期双向交叉注意力解码器，导出自动剥离）
  - `--local_gloss_weight 0.08 --local_gloss_freq_power 0.35`（中低频词重加权）
  - `--concat_augment_probability 0.20`（跨句拼接增强）
- 优化与正则：Cosine LR `5e-4 -> 1e-6`，`epochs=28`，`warmup_epochs=2`，`ema_decay=0.998`，`batch_size=2, accumulation_steps=16`（峰值显存严格控制在 `75%` 以内）。

- [ ] **Step 2: 运行 32-microbatch CUDA 冒烟预检与 ONNX 动态变长对齐门禁**

Run:
```powershell
& E:\python\python.exe -u -X utf8 scripts/train/run_stage_d7_queue.py --smoke --tag 20261201_d7
```
Expected:
- 32 microbatch 完成 2 次真实优化器更新，`amp_overflow_total == 0`；
- 拼接样本与非拼接样本各项损失有限、无 NaN；
- 导出临时 ONNX FP16 成功，`BiDirectionalGlossAttentionDecoder` 与 `feat_kd_proj` / `local_gloss` 0 个节点进入 ONNX 图，体积 `< 50.0 MiB`，变长 `[16, 64, 96, 208]` 对齐通过。

- [ ] **Step 3: 启动无人值守 Stage D7 全量训练 + 同轨 Soup + Dev 嵌套 OOF 评估**

Run:
```powershell
& E:\python\python.exe -u -X utf8 scripts/train/run_stage_d7_queue.py --resume --tag 20261201_d7
```
Expected 阶段验收门禁（全部在 Dev-1077 上判定）：
1. **纯声学单模型（Stage D7 + 同轨 Soup + BN 重校准）**：Dev WER **≤ 34.15%**（对比 D5 `35.45%` 净降 ≥1.30 pp，配对句级 20,000 次 bootstrap 改善概率 `> 0.99`）；
2. **单声学模型 + 端侧轻量 `NeuralGlossLM` N-best MBR**：Dev 严格嵌套 2-Fold OOF WER **≤ 33.55%**；
3. **长尾与长句改善验证**：`11–50` 词频桶 `sub_plus_del_rate` 低于 D5 的 `56.36%`，`11+` 长句桶 WER 低于 D5 的 `40.88%`。

- [ ] **Step 4: 导出最终 Android ONNX 资产并执行唯一一次冻结 Blind Test（1,176 句）评估**

仅在 Step 3 门禁通过后执行**一次**冻结盲测与端侧导出：
```powershell
& E:\python\python.exe -u -X utf8 scripts/deploy/export_onnx_models.py `
  --recognizer-checkpoint output/stage_d7_soup_20261201_d7/best_trajectory_soup_bn_recal.pt `
  --output-dir output/stage_d7_onnx_export_20261201
& E:\python\python.exe -u -X utf8 scripts/evaluation/run_stage_d7_frozen_test.py `
  --d7-checkpoint output/stage_d7_soup_20261201_d7/best_trajectory_soup_bn_recal.pt `
  --lm-onnx output/stage_d7_p1_gloss_lm_onnx/gloss_lm_fp16.onnx `
  --oof-config output/stage_d7_eval_20261201_d7/nested_oof_summary.json `
  --output-dir output/stage_d7_final_delivery_20261201
```
Expected:
- 报告两行严格分离的盲测成绩：
  - `d7_conformer_v2_single_acoustic`：Test WER **≤ 32.8%**
  - `d7_conformer_v2_single_plus_pocket_lm_mbr`：Test WER **32.0% ~ 32.6%**
- 若连接真机（如 vivo S50），运行 `P0DeviceBenchmarkTest` 复核特征推理延迟 `≤ 430 ms` 且端侧解码与桌面逐句一致，随后合入 `android/app/src/main/assets/`。

- [ ] **Step 5: 最终回归测试与提交**

```powershell
& E:\python\python.exe -m pytest tests/test_trajectory_soup.py tests/test_neural_gloss_lm_onnx.py tests/test_conformer_v2_and_aux_aed.py tests/test_local_gloss_freq_and_concat.py tests/test_omni_teacher_cache.py -q
git add scripts/train/run_stage_d7_queue.py scripts/deploy/export_onnx_models.py scripts/deploy/csl_daily_contract.py
git commit -m "feat(d7): complete Stage D7 single-student training, ONNX export, and blind test pipeline"
```
