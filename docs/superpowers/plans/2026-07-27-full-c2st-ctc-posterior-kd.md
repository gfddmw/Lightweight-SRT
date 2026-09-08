# Full C2ST and CTC Path Posterior Distillation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task.

**Goal:** Replace the current training-only C2ST-lite auxiliary decoder with a full contextual sequence transducer and replace interpolated frame-logit KD with ground-truth-conditioned CTC path-posterior distillation.

**Architecture:** Add a reusable log-domain CTC forward-backward module that exposes per-time posterior mass over the target-expanded CTC lattice, then distill the teacher posterior onto the student timeline. Add a compact C2ST module with causal gloss-prefix language encoding, recurrent visual/language contextualization at every `(visual time, emitted gloss count)` state, chunk- and video-level conditional transduction losses, sequence calibration, cross-level KL consistency, and conditional beam decoding. Keep C2ST-lite and the existing frame KD modes available for backward compatibility.

**Tech Stack:** Python 3.10+, PyTorch, pytest, the existing CSLT training/evaluation stack.

---

## Task 1: Lock down the mathematical kernels with failing tests

- [x] Create `tests/test_ctc_path_kd.py`.
- [x] Verify a tiny forward-backward CTC negative log-likelihood equals `torch.nn.CTCLoss`.
- [x] Verify posterior mass sums to one at every valid time, including repeated targets.
- [x] Verify teacher/student path KL is near zero for identical distributions and remains finite with different time lengths.
- [x] Verify gradients flow only into student logits.
- [x] Create `tests/test_c2st.py`.
- [x] Compare conditional transduction loss against brute-force enumeration on a tiny lattice.
- [x] Verify prefix-conditioned states are causal and padding-invariant.
- [x] Verify chunk/video/calibration/KL terms are finite and differentiable.
- [x] Verify conditional beam decoding can emit non-independent gloss prefixes.
- [x] Run the new tests and record the expected import/feature failures before production edits:
  `E:\python\python.exe -m pytest tests/test_ctc_path_kd.py tests/test_c2st.py -q`.

## Task 2: Implement CTC path-posterior distillation

- [x] Add `src/student_model/architecture/ctc_path_kd.py`.
- [x] Implement target expansion `[blank, y1, blank, ..., yU, blank]`.
- [x] Implement log-domain alpha/beta recurrences with the standard CTC repeated-label skip constraint.
- [x] Return normalized state posteriors and the exact target-conditioned log-likelihood.
- [x] Map student targets to teacher vocabulary ids through the existing teacher-to-student class map.
- [x] Align teacher posterior trajectories to the student valid timeline, renormalize, and compute `KL(teacher || student)`.
- [x] Mask invalid samples safely and expose diagnostics for valid sample count and posterior entropy.
- [x] Integrate `kd_type=ctc_path_posterior` into `MultiTaskLoss` without changing legacy frame KD behavior.
- [x] Run `tests/test_ctc_path_kd.py` and the existing logit-loss tests.

## Task 3: Implement the complete C2ST computation path

- [x] Add `src/student_model/architecture/c2st.py`.
- [x] Implement a causal gloss language model over teacher-forced gloss prefixes, with optional pretrained state loading and optional freezing.
- [x] Build local/chunk and global/video contextual states for every `(time, emitted-count)` lattice state.
- [x] Implement recurrent cross-modal fusion and state-conditioned blank/next-gloss probabilities.
- [x] Implement conditional sequence transduction dynamic programming in log space.
- [x] Implement sequence-level edit calibration without division-by-zero for exact paths.
- [x] Implement chunk/video loss aggregation and symmetric cross-level KL consistency.
- [x] Implement prefix beam inference using the same conditional state transition probabilities.
- [x] Preserve `C2STLiteDecoder` for old checkpoints and recipes.
- [x] Run `tests/test_c2st.py`.

## Task 4: Wire both features into training and checkpoints

- [x] Add a `full_c2st_path_kd_v1` recipe with path KD, feature KD, and full C2ST enabled.
- [x] Extend CLI/config validation for `c2st_type`, C2ST loss weights, gloss-LM options, and path-KD options.
- [x] Instantiate the full C2ST sidecar from model output dimensions and include its parameters in the optimizer.
- [x] Compute full C2ST loss from encoder and adapted features using ground-truth gloss sequences.
- [x] Save/load the sidecar, optimizer, scheduler, recipe, and all new hyperparameters while accepting old `c2st_decoder_state_dict` checkpoints.
- [x] Include per-component C2ST and path-posterior diagnostics in training logs and run metadata.
- [x] Add/update focused tests in `tests/test_train_cslt.py` and `tests/test_logit_loss.py`.

## Task 5: Wire conditional decoding into evaluation

- [x] Add an optional full-C2ST decoding path to `evaluate_cslt.py`.
- [x] Reconstruct the sidecar from checkpoint/run metadata and load its state.
- [x] Use ordinary CTC decoding by default so existing evaluations remain unchanged.
- [x] When requested, run conditional beam decoding and report its WER.
- [x] Add a focused evaluation/checkpoint compatibility test.

## Task 6: Verify the integrated implementation

- [x] Run focused tests:
  `E:\python\python.exe -m pytest tests/test_ctc_path_kd.py tests/test_c2st.py tests/test_sequence_soft_ctc_kd.py tests/test_train_cslt.py -q`.
- [x] Run all architecture and training tests:
  `E:\python\python.exe -m pytest tests -q`.
- [x] Run `compileall` on changed Python modules.
- [x] Run a small CPU synthetic forward/backward smoke test for the combined recipe.
- [x] Inspect the final diff for accidental changes to the user's existing work.
- [x] Document the exact implementation, verification results, launch command, expected memory impact, and the distinction between architectural completeness and reproducing the paper's large Swin-T/BERT configuration.
