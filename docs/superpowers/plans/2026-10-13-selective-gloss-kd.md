# Selective gloss KD implementation plan

> Execute inline using the executing-plans workflow; preserve existing workspace changes.

**Goal:** Add train-only, occurrence-level selective MSKA distillation with a frozen copy of the initialization preserving already correct words.

**Architecture:** Greedy CTC collapse and deterministic edit alignment determine correctness independently of forced alignment. Learn from the teacher only where it matches GT and the reference does not; preserve reference distributions where the reference matches GT. GT CTC always remains. Reuse GT Viterbi pooling for temporal correspondence, never for correctness. Normalize both losses by all GT words, with independent weights.

**Tech stack:** PyTorch, existing CSLT trainer/cache validation, pytest.

- [x] Add failing tests in `tests/test_selective_gloss_kd.py`: repeated occurrences, substitutions/deletions/insertions, selective/protection masks, padding, finite gradients and detached targets, low confidence, invalid alignment, mapped vocabulary, CTC composition.
- [x] Implement `src/student_model/architecture/selective_gloss_kd.py` and integrate `ctc_selective` in `logit_loss.py`. Run `E:/python/python.exe -m pytest tests/test_selective_gloss_kd.py -q`.
- [x] Add trainer tests before integration: frozen independent reference, parser validation, one optimizer step and persisted diagnostics. Add checkpoint hash/selection metadata; disallow selective resume until reference provenance can be guaranteed. Reference uses FP32 eval/no-grad and is excluded from optimizer. Keep student BN policy unchanged.
- [x] Prepare a reproducible two-epoch command manifest: CTC, ordinary gloss KD, selective-only, selective+preservation. All other settings identical. Default command only prepares files; no training starts implicitly. Test config equivalence and output refusal.
- [x] Run regression suite and actual CUDA train-batch smoke with existing initialization/cache, without saving/replacing checkpoints. Save evidence and document scope, formula, launch instructions, and absence of measured WER improvement.

Verification: 226 tests and 3 subtests passed. Real CUDA 32 samples / one optimizer step passed; additionally audited 512 train samples and verified a nonzero, finite real new-teacher-only gradient. Candidate gain coverage 94/3671 (2.56%). See `docs/csl-daily-selective-distillation.md`. No full experiment or monitoring automation started.

## Acceptance

`L = L_CTC + 0.1 L_new_teacher + 0.1 L_preserve` for the proposed configuration; ablation disables preservation. Insertion errors are not protected as correct GT words. Gates depend on the frozen reference, not the evolving student. Both sources are detached. Zero coverage produces differentiable zero. Reference parameters and BN buffers remain byte-identical. Full Dev retains FP32 beam10/topk12/T1.9/blank_bias=-0.12 and epoch0 selection.
