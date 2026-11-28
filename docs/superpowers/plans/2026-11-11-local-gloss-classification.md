# 局部词片段分类辅助监督实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Preserve existing experiments and dirty workspace changes; no automatic commits or full training launch in this task.

**Goal:** Add optional training-only local gloss classification to the existing temporal-augmentation + sequence-KD recipe, verify the implementation, and provide runnable matched-control training commands.

**Architecture:** Use detached student GT-CTC Viterbi alignment at the existing stride4 timeline to identify each gloss occurrence's nonblank frames. Mean-pool encoder_feat over accepted occurrences and classify with a separate LayerNorm+Linear head owned by the criterion. Confidence is an automatic alignment proxy, not verified manual segmentation. Keep main CTC and sequence KD unchanged; all Train samples remain in the main loss. The auxiliary head is absent from deployment model state.

**Tech Stack:** Existing PyTorch CUDA trainer and CTC alignment utilities, pytest, Python experiment CLI.

## Frozen initial experiment design

- Initialize both arms from `work_dir/CSL/sequence_kd_20261111/R1/best_model_by_dev_wer.pt`, SHA256 `dafaaffae0c4d93638c48a793a1bcebbbe34c09ea2ee4a5b8bcd7e5f262b704e`, expected Dev WER38.33353725682124.
- Both arms retain sequence KD weight0.1, the existing complete Train candidate cache, token normalization, time augmentation0.8–1.2, seed42, batch2/accum16, AMP, AdamW lr1e-5/encoder0.5/weight_decay1e-4, same Dev protocol and early stopping.
- Control local weight0; experimental local weight0.05, minimum mean aligned-GT posterior0.3, minimum assigned frames1. These are starting experimental settings, not proven optimal or a new WER result.
- Auxiliary loss is sum CE over accepted occurrences / ALL batch GT words. Record accepted/rejected tokens, invalid alignments, confidence sum and frame count. Zero acceptance must yield differentiable zero and visible diagnostics.
- Viterbi target/alignment logits detached; auxiliary gradients must reach encoder features and head only. Target repeated occurrences remain distinct; no padded frames may enter confidence or pooling.
- No frequency reweighting, contrastive objective, new architecture or tokenizer is added in this first comparison.
- CLI validates finite weights/confidence, positive min frames, appropriate feature channels, incompatible auxiliary combinations, and checkpoint objective identity. Defaults preserve previous modes and deployment state.

## Tasks

- [x] Add `src/student_model/architecture/local_gloss_classification.py` and tests: controlled alignment/CE, repeated occurrences, padding, confidence rejection, zero accepted tokens, invalid inputs, detached targets and encoder/head gradients.
- [x] Integrate optional loss/encoder_feat argument, trainer flags, optimizer/head-state persistence, resume configuration guard and count diagnostics. Add meaningful main-entry tests; old configurations keep defaults.
- [x] Add a matched experiment launcher with control/local/both modes, safe new output directories, checkpoint/cache/source validation, fixed full-Dev protocol and completion audits. Test command equality, changed input rejection, output preservation and mode selection. Source/input identity and smoke parameter-change evidence are required.
- [x] Run targeted regression and independent review, then actual CUDA short training (smoke budget only) to verify finite parameter updates, auxiliary acceptance and full-Dev initialization reproduction. 243checks passed; both actual CUDA arms completed32microbatches/two updates with noAMPskips. Initial fullDev38.333537% reproduced. Local accepted388/420words and head/student hashes changed, finite optimizer states verified.
- [x] Save instructions with exact commands; do not automatically start the complete experiment. State clearly that correctness checks do not establish WER or latency improvement. See `docs/csl-daily-local-gloss-training.md`; complete training directory remains absent.
