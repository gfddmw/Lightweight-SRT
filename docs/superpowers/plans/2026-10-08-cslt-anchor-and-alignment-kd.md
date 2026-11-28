# CSLT Anchor Protection and Alignment-Tolerant KD Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve the proven hand42 CSLT solution while measuring body/face value independently and replacing exact-index frame KD with a local CTC-alignment-tolerant objective.

**Architecture:** Keep the existing four-part ST-GCN and native-frame KD path backward compatible. Add a teacher-centric local temporal-window KL loss that lets each informative teacher frame match a nearby student frame, staged freezing and reduced learning rate for transferred hand/adapter/head parameters, and explicit body/face scale controls with optional full-Dev ablation evaluation. Record anchor drift and learned gates so a run can demonstrate whether it improved by using new modalities rather than by silently rewriting the anchor.

**Tech Stack:** Python 3.11, PyTorch, pytest, CSL-Daily CTC evaluation.

---

### Task 1: Add alignment-tolerant CTC knowledge distillation

**Files:**
- Modify: `tests/test_logit_loss.py`
- Modify: `src/student_model/architecture/logit_loss.py`

- [ ] **Step 1: Write failing loss tests**

Add tests that import `CTCWindowKDLoss`, construct a one-step-shifted teacher/student peak pattern, and assert that radius 1 produces a near-zero loss while exact-index KD remains positive. Add validation tests for a negative radius and blank-frame weights outside `[0,1]`, plus a `MultiTaskLoss(kd_type="ctc_window")` combination test.

- [ ] **Step 2: Run the loss tests and verify RED**

Run: `python -m pytest tests/test_logit_loss.py -q`

Expected: collection fails because `CTCWindowKDLoss` does not exist.

- [ ] **Step 3: Implement the minimum local-window objective**

Implement `CTCWindowKDLoss` with the same class-map contract as `SequenceKDLoss`. Interpolate only when teacher and student lengths differ, compute temperature-scaled teacher probabilities once, compare every teacher frame with student frames in `[-radius, +radius]`, take the minimum valid KL per teacher frame, and weight frames by `blank_frame_weight + (1 - blank_frame_weight) * (1 - teacher_blank_probability)`. Normalize by the sum of valid weights and preserve gradients only through student logits.

Extend `MultiTaskLoss` with `kd_window_radius` and `kd_blank_frame_weight`; select `SequenceKDLoss` for `native_frame` and `CTCWindowKDLoss` for `ctc_window`.

- [ ] **Step 4: Run the loss tests and verify GREEN**

Run: `python -m pytest tests/test_logit_loss.py -q`

Expected: all loss tests pass.

- [ ] **Step 5: Commit when authorized**

```powershell
git add tests/test_logit_loss.py src/student_model/architecture/logit_loss.py
git commit -m "feat: add alignment-tolerant CTC distillation"
```

### Task 2: Protect the transferred hand42 anchor

**Files:**
- Modify: `tests/test_train_cslt.py`
- Modify: `src/student_model/train_cslt.py`

- [ ] **Step 1: Write failing anchor tests**

Add tests around small named modules that assert the anchor consists of every `encoder.*.hand_net` parameter plus `temporal_adapter` and `ctc_head`; freezing makes those parameters non-trainable and places their BatchNorm modules in evaluation mode while body, face, and residual gates remain trainable. Assert that the holistic optimizer exposes `anchor` and `auxiliary` parameter groups with the configured learning-rate ratio.

- [ ] **Step 2: Run the trainer tests and verify RED**

Run: `python -m pytest tests/test_train_cslt.py -q`

Expected: imports fail because the anchor helpers do not exist.

- [ ] **Step 3: Implement staged protection and drift measurement**

Add `iter_hand42_anchor_parameters`, `set_hand42_anchor_trainable`, `capture_parameter_reference`, and `relative_parameter_drift`. Extend holistic optimizer construction to isolate anchor and auxiliary parameters. Add CLI options `--anchor_freeze_epochs` and `--anchor_lr_scale`, reject anchor freezing outside `holistic77`, freeze the anchor after every `model.train()` call during its protected epochs, and unfreeze it afterward at the reduced group LR.

Capture the initialized anchor after checkpoint transfer. Log and checkpoint per-epoch relative drift so the selected model carries evidence that the original solution was preserved.

- [ ] **Step 4: Run the trainer tests and verify GREEN**

Run: `python -m pytest tests/test_train_cslt.py -q`

Expected: all trainer tests pass.

- [ ] **Step 5: Commit when authorized**

```powershell
git add tests/test_train_cslt.py src/student_model/train_cslt.py
git commit -m "feat: protect transferred CSLT anchor"
```

### Task 3: Make body and face contribution measurable

**Files:**
- Modify: `tests/test_four_part_stgcn.py`
- Modify: `tests/test_train_cslt.py`
- Modify: `src/student_model/architecture/four_part_stgcn.py`
- Modify: `src/student_model/train_cslt.py`

- [ ] **Step 1: Write failing part-control tests**

Add a deterministic fusion test showing that `body_scale=0` removes only the body correction and `face_scale=0` removes only the face correction. Add trainer tests for the four declared modes: `hands`, `hands_body`, `hands_face`, and `all`, and for gate diagnostics containing raw gates, `tanh` gates, scales, and effective gates for all three streams.

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `python -m pytest tests/test_four_part_stgcn.py tests/test_train_cslt.py -q`

Expected: failures show missing body/face scale controls and diagnostics.

- [ ] **Step 3: Implement scales, diagnostics, and optional ablations**

Add non-persistent `body_scale` and `face_scale` runtime attributes to every `FourPartStreamSTGCN` and apply them only to the corresponding residual term. Add `set_holistic_part_mode` and `collect_holistic_gate_diagnostics` helpers. Expose `--holistic_parts` and `--evaluate_part_ablations`; when ablation evaluation is enabled, evaluate `hands`, `hands_body`, `hands_face`, and `all`, restore the training mode, store every result in `dev_metrics_epoch_N.json`, and continue checkpoint selection using the configured primary mode.

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `python -m pytest tests/test_four_part_stgcn.py tests/test_train_cslt.py -q`

Expected: all focused tests pass.

- [ ] **Step 5: Commit when authorized**

```powershell
git add tests/test_four_part_stgcn.py tests/test_train_cslt.py src/student_model/architecture/four_part_stgcn.py src/student_model/train_cslt.py
git commit -m "feat: measure holistic part contributions"
```

### Task 4: Wire reproducible configuration and recommended recipe

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `docs/csl-daily-retained-training.md`

- [ ] **Step 1: Add CLI validation coverage**

Extend parser tests to require both `native_frame` and `ctc_window`, reject invalid window/blank weights, and require a transferred hand42 checkpoint when anchor freezing is requested.

- [ ] **Step 2: Run parser tests and verify RED**

Run: `python -m pytest tests/test_train_cslt.py -q`

Expected: new parser/validation assertions fail.

- [ ] **Step 3: Wire and document the recipe**

Pass all new KD arguments to `MultiTaskLoss`, persist the new schedule, scales, skeleton directories, scheduler, early stopping, and augmentation controls in `run_metadata.json`, and document a recommended run with `ctc_window`, radius 2, blank-frame weight 0.1, two anchor-frozen epochs, anchor LR scale 0.1, and part-ablation evaluation. State that this is a candidate recipe whose WER must be established by a new full training run.

- [ ] **Step 4: Run focused and regression verification**

Run:

```powershell
python -m pytest tests/test_logit_loss.py tests/test_train_cslt.py tests/test_four_part_stgcn.py tests/test_evaluate_cslt.py tests/test_cslt_dataset.py -q
python src/student_model/train_cslt.py --help
```

Expected: all selected tests pass and the CLI lists the new controls.

- [ ] **Step 5: Commit when authorized**

```powershell
git add src/student_model/train_cslt.py docs/csl-daily-retained-training.md tests/test_train_cslt.py
git commit -m "docs: add protected holistic CSLT recipe"
```

### Task 5: Final verification

**Files:**
- Verify only; no new production changes.

- [ ] **Step 1: Run the complete Python test suite**

Run: `python -m pytest -q`

Expected: all repository Python tests pass.

- [ ] **Step 2: Inspect the final diff**

Run: `git diff --check` and `git diff --stat`.

Expected: no whitespace errors; only the intended loss, training, four-part-model, tests, plan, and retained-training documentation are changed by this work.

- [ ] **Step 3: Report the remaining empirical gate**

Do not claim an accuracy improvement without a new complete CSL-Daily training run and the same FP32 calibrated beam evaluation used for the 38.6272% baseline. Report implementation/test status separately from model-quality status.
