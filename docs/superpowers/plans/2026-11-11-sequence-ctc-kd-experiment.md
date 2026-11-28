# 时间增强与 N-best CTC 序列蒸馏实验

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Preserve the current dirty workspace and all deployed assets; new experiments use new output directories. No automatic commits.

**Goal:** Implement and actually exercise Train-only sequence distillation with the existing MSKA teacher; run a matched temporal-augmentation GT-CTC control and KD experiment on complete CSL-Daily Train/Dev. WER<35% remains an objective, not a guaranteed result.

**Architecture:** A validated offline teacher cache generates unique N-best gloss sequences plus GT. Raw teacher CTC probabilities weight differentiable student CTC sequence losses, independent of teacher/student time axes. Both arms use GT-token-normalized CTC and the same time augmentation, initialization, optimizer, data order, Dev decoding and training budget. Training-only changes preserve the student deployment graph.

**Tech Stack:** Existing PyTorch CUDA training, hand42 three-stream ST-GCN, MSKA fused raw FP32 cache, standard Python/JSON provenance, pytest.

## Scope and decisions

- Work in the existing `codex/android-front-end-alignment-optimization` checkout because required uncommitted training integrations and local datasets are here; preserve unrelated edits. This session's existing work-in-place execution continues.
- Initialize both arms from the retained time-augmentation checkpoint `work_dir/CSL/edge_task2_recovery_20261016/E2/best_model_by_dev_wer.pt`, expected full-Dev WER 38.45589134956564. This is weights-only initialization, not optimizer resume.
- Candidate generation K=8, beam=8, top-k=12, raw temperature1, no blank bias/LM/word bonus; add GT if absent and recompute exact CTC scores.
- GT CTC and KD each divide summed sequence NLL by the batch's total GT words. Both arms change from the historical per-sentence CTC normalization; the new same-budget control prevents attributing that change to KD.
- KD coefficient selected using Train-only finite gradient/proportion probe, then frozen. Default engineering starting point 0.1; no selection on Dev among coefficients.
- Start with a real small Train candidate smoke and backward/Adam stress test. Full training only after cache/gradient/Dev-reproduction/source checks pass.
- Both arms use seed42, AdamW lr1e-5, encoder LR0.5, weight_decay1e-4, temporal resampling0.8–1.2, AMP and the same activation-memory policy. Actual long-sequence preflight rejected batch4/no-offload for CUDA OOM; both formal arms use batch2/accum16 (effective32), no activation offload, allocator cap0.7. This preserves sample count per update, not BN/microbatch weighting equivalence with the historical recipe. Up to10 epochs, plateau scheduler and patience3/start3; report actual updates and any overflow skips.
- Dev fixed1077 sentences/8173 words, FP32, batch8, beam10/topk12/temp1.9/blankbias−0.12, noLM. Test is not accessed for training or selection. No APK replacement in this experiment.

## Tasks

- [x] Add exact sequence KD with brute-force tiny CTC-path, gradient, padding, repeated-token, impossible-candidate and malformed-target tests.
- [x] Add Train-only cache builder/loader with tensor and provenance hashes, exact re-scoring, complete/partial coverage markers, no Dev/Test target loading and no overwrite.
- [x] Integrate separate sequence candidate rows after augmentation into dataset/collation and trainer, preserving raw-teacher time-alignment guards and old mode defaults.
- [x] Add matching token normalization and checkpoint/cache identity validation; ensure changed normalization or cache cannot silently resume an old run. Sequence coefficient/schedule changes are also rejected.
- [x] Run focused regression tests and review correctness before freezing source snapshots. 254 regression checks passed; independent review completed. Review caught and corrected preflight candidate attachment and mismatched AMP initial scale before actual model execution.
- [x] Generate actual teacher cache smoke then complete Train cache; retain per-sample hypotheses and source identities. Complete18401Train /152052candidates, source hash in candidate audit.
- [x] Reproduce initial full Dev, verify meaningful KD gradients and valid Adam updates on real Train samples, stress the longest sequences and record runtime/memory. Batch2 preflight passed both arms, fullDev38.455891%, two actual optimizer updates each, weightedKD/GTlogitgradient ratio0.09144. Failed batch4 preflight retained.
- [x] Freeze two commands and provenance, launch the complete controlled experiments with persistent logs and fail-closed state transitions. Runner55948, firstR1 trainer53496; R0queued. Live status in `work_dir/CSL/sequence_kd_20261111/manifest.json`; launching does not mark final experiment results complete.
- [x] Recompute final per-epoch Dev S/D/I, paired changes, checkpoint hashes, and compare trained best versus epoch0. Both arms completed normally at epoch5 early stop; bestepoch2 R0=38.419185%, R1=38.333537%, only7 fewer edits forKD. Pairedbootstrap95%CI includes0. Full audit in `output/sequence-kd-20261111/final-result-audit.json`; no35% success, Test, deployment or phone latency claim.

## Acceptance boundaries

Implementation tests certify probability/data handling, not WER gains. Cache creation is not student training. Launch is not completion. Full-Dev WER<35% requires at most2860 edit errors; gains of a few errors require cautious interpretation. Phone inference latency remains unmeasured until real-device validation; this training changes no inference operators.
