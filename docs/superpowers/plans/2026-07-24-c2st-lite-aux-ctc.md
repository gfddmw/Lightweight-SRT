# C2ST-lite + Dual Auxiliary CTC Implementation Plan

> **Execution note:** Implement directly on the current `codex/kd-cache-quality-gate`
> branch because the WLASL/KD work required by this change is uncommitted in the
> current worktree. Creating a clean worktree would omit those in-scope changes.

**Goal:** Add a controlled `c2st_lite_aux2_v1` training recipe that starts from
WLASL encoder weights, keeps the existing final CTC and logits KD, adds two
training-only auxiliary CTC heads, and adds a lightweight contextual gloss
decoder whose loss is masked by true gloss lengths.

**Architecture:** Keep `CSLTModel` and its deployable checkpoint unchanged. Add
training-only modules beside it: auxiliary CTC heads on `encoder_feat` (768-d)
and `adapted_feat` (1024-d), plus a two-layer causal Transformer decoder that
cross-attends to `adapted_feat`. Save and restore all training-only modules in
epoch checkpoints. The C2ST-lite decoder is an auxiliary context objective;
normal evaluation continues to use the existing CTC head and decoder.

**Tech stack:** PyTorch, `nn.TransformerDecoder`, CTC loss, masked cross-entropy,
`unittest`/pytest.

---

## Task 1: Specify C2ST-lite behavior with failing tests

**Files:**
- Create: `tests/test_c2st_lite.py`

1. Test shifted decoder inputs use a dedicated BOS token and never infer
   padding from gloss value `0`.
2. Test output shape and causal/context gradient flow.
3. Test changing padded target ids does not change masked CE.
4. Run the test file and confirm it fails because the module does not exist.

## Task 2: Specify dual auxiliary CTC behavior with failing tests

**Files:**
- Modify: `tests/test_auxiliary_ctc.py`
- Modify: `tests/test_train_cslt.py`

1. Test `MultiTaskLoss` accepts two named auxiliary logits and weights.
2. Test the total equals final CTC plus both weighted auxiliary losses.
3. Test the new recipe, CLI flags, and auxiliary-weight decay schedule.
4. Test optional dual-head and C2ST module state restoration.
5. Run focused tests and confirm the expected failures.

## Task 3: Implement the focused C2ST-lite module

**Files:**
- Create: `src/student_model/architecture/c2st_lite.py`

1. Implement shifted decoder input construction using dedicated BOS/PAD ids.
2. Implement a light visual projection, token/position embeddings, two-layer
   causal Transformer decoder, and gloss classifier.
3. Implement length-masked cross-entropy in float32 for AMP stability.
4. Validate tensor shapes, lengths, and maximum sequence length.

## Task 4: Extend the loss without breaking the legacy auxiliary CTC API

**Files:**
- Modify: `src/student_model/architecture/logit_loss.py`

1. Add named auxiliary CTC weights for encoder and adapter levels.
2. Accept a mapping of named logits and compute one loss per enabled level.
3. Preserve `aux_ctc_weight` plus tensor `auxiliary_logits` as the legacy
   single-head path.
4. Add optional C2ST loss and weight to the combined objective.

## Task 5: Integrate training, recipe, save, and complete resume

**Files:**
- Modify: `src/student_model/train_cslt.py`

1. Add recipe `c2st_lite_aux2_v1`: logits KD 0.03, encoder auxiliary CTC 0.03,
   adapter auxiliary CTC 0.05, fixed late auxiliary decay from epoch 8 through
   epoch 10 to 0 (remaining at 0 if total epochs are later extended), and
   C2ST-lite CE 0.20.
2. Add explicit CLI/config validation for the two heads, schedule, and decoder.
3. Build both heads and the decoder only when their weights are enabled.
4. Feed `encoder_feat`, `adapted_feat`, gloss ids/lengths, and output lengths
   into the new objectives.
5. Add module parameters to the task optimizer group.
6. Save/restore dual heads and decoder in full epoch checkpoints and save their
   best-total-loss state files.
7. Include all behavior-changing fields in run metadata and resume
   compatibility checks.

## Task 6: Verify and hand off the WLASL-from-scratch command

**Files:**
- Test: `tests/test_c2st_lite.py`
- Test: `tests/test_auxiliary_ctc.py`
- Test: `tests/test_train_cslt.py`
- Test: full `tests/`

1. Run focused tests.
2. Run the complete test suite.
3. Run a one-batch forward/backward smoke test with the new modules.
4. Verify `train_cslt.py --help` exposes the new recipe and flags.
5. Provide the exact PowerShell command using `--load_weights` (not
   `--load_model_checkpoint` or `--resume_checkpoint`) so the model genuinely
   restarts from WLASL initialization.
