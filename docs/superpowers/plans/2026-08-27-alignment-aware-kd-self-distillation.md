# Alignment-Aware KD and Intermediate Self-Distillation Plan

> **For Codex:** Execute this plan in the current workspace, preserving unrelated user changes. Use test-first changes and run the focused tests after each task.

**Goal:** Improve the CSL-Daily ST-GCN student distillation pipeline without increasing the exported Android model size or inference cost.

**Architecture:** Keep the deployed `CSLTModel` unchanged. During training, use the existing target-conditioned CTC path-posterior KD for the external teacher, and add a training-only auxiliary CTC head after the encoder. The final student output acts as a detached teacher for that intermediate head, so the encoder receives alignment-aware self-distillation gradients. Give external KD and self-KD independent warmup/decay schedules and expose gradient-ratio diagnostics so harmful KD weights can be rejected early.

**Tech Stack:** PyTorch, CTC forward-backward posterior KD, pytest, existing `train_cslt.py` recipe/CLI system.

---

### Task 1: Add alignment-aware intermediate self-distillation loss

**Files:**
- Modify: `src/student_model/architecture/logit_loss.py`
- Test: `tests/test_intermediate_self_kd.py`

1. Write tests asserting that self-KD is zero-weight compatible, backpropagates to the intermediate logits but not through the detached final-teacher logits, ignores padded frames, and produces a finite loss for unequal timelines.
2. Run `pytest tests/test_intermediate_self_kd.py -q` and confirm the tests fail for the missing behavior.
3. Add `IntermediateCTCSelfDistillationLoss`, implemented with the existing `CTCPathPosteriorKDLoss` and an identity vocabulary map.
4. Integrate it into `MultiTaskLoss` behind an independent `self_kd_weight` and emit `self_kd` diagnostics.
5. Re-run the focused test until it passes.

### Task 2: Wire schedules, recipe, checkpoint state, and gradient diagnostics

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`

1. Add failing tests for a dedicated `holistic77_path_self_kd_v1` recipe, self-KD scheduling, automatic encoder auxiliary-head creation, and effective-weight persistence.
2. Run the focused tests and confirm the intended failures.
3. Add CLI options for self-KD weight/temperature/warmup/decay and connect them to `MultiTaskLoss`.
4. Ensure the training-only encoder auxiliary head is created whenever self-KD is enabled, included in the optimizer/checkpoint, and never added to `CSLTModel` export state.
5. Add once-per-epoch gradient ratio/cosine diagnostics for external KD and self-KD alongside the existing feature-KD diagnostics.
6. Add a conservative recipe: weak external path KD, no feature KD/C2ST, encoder auxiliary CTC plus intermediate self-KD, and late decay to zero.
7. Re-run focused training tests.

### Task 3: Document reproducible restart and ablation commands

**Files:**
- Create: `docs/kd_retraining.md`

1. Document the recommended single-run command using the dedicated recipe and the repository's existing teacher/checkpoint/cache paths.
2. Document a three-weight ablation (`0.001`, `0.003`, `0.01`) and seed confirmation, with the rule that KD gradient ratio should remain roughly 5–15% of the CTC gradient norm.
3. Document acceptance gates: full Dev/Test WER, Android raw-video WER, model size/parameter equality, and latency regression check.

### Task 4: Verify compatibility and handoff

**Files:**
- Test: `tests/test_ctc_path_kd.py`
- Test: `tests/test_auxiliary_ctc.py`
- Test: `tests/test_train_cslt.py`
- Test: `tests/test_intermediate_self_kd.py`

1. Run the focused KD/auxiliary/training tests.
2. Run syntax/import checks for modified modules.
3. Inspect the diff and confirm no deployed-model architecture parameters were added.
4. Report the exact launch command, expected output directory, and the distinction between model-quality targets and results that still require actual retraining.
