# WLASL Reproducibility and 38.28% Recovery Implementation Plan

> **Goal:** Close every known WLASL randomness/audit gap, prove repeated runs consume identical data and initialize identically, then use bounded recovery experiments to try to meet or exceed the historical 38.28% Top-1 result.

## Baseline facts

- Historical run: aligned base 37.13% Top-1, refined result 38.28%.
- Current regenerated run: aligned base 35.64%, refined epoch 40 result 37.10%.
- The current refinement still adds 1.46 points, so the first recovery target is the nondeterministic base/data pipeline, followed by low-cost refinement from the current 37.10% checkpoint.
- Current WLASL training does not seed Python/NumPy/PyTorch, DataLoader workers, or DataLoader generators; it does not enable deterministic CUDA behavior or persist input hashes.

## Task 1: Lock the reproducibility contract with failing tests

**Files**

- Create: `tests/test_wlasl_reproducibility.py`
- Create: `src/student_model/distillation/reproducibility.py`

**Steps**

1. Add tests proving that equal seeds produce equal Python, NumPy, and PyTorch sequences.
2. Add tests proving that equal DataLoader generators produce the same shuffled order and worker-side NumPy/Python augmentation samples.
3. Add tests proving SHA-256 file and directory manifests are stable under enumeration-order changes and change when file contents change.
4. Add a test for the WLASL processor CLI contract (`seed`, deterministic mode, warning mode, input hash mode).
5. Run only the new tests and confirm they fail because the implementation is absent.

## Task 2: Implement deterministic runtime and input manifests

**Files**

- Create: `src/student_model/distillation/reproducibility.py`
- Modify: `src/student_model/distillation/processor.py`
- Modify: `src/student_model/distillation/io.py`

**Steps**

1. Implement `seed_everything()` for `random`, NumPy, CPU/CUDA PyTorch, cuDNN, deterministic algorithms, and `CUBLAS_WORKSPACE_CONFIG`.
2. Implement top-level `seed_worker()` using `torch.initial_seed() % 2**32`.
3. Implement independent train/test `torch.Generator` instances derived from the run seed.
4. Add parser options:
   - `--seed`
   - `--deterministic`
   - `--deterministic_warn_only`
   - `--input_hash_mode`
5. Invoke deterministic setup immediately after arguments are loaded and before model construction, GPU initialization, and dataset construction.
6. Pass `worker_init_fn` and the appropriate generator into both DataLoaders.
7. Build `reproducibility_manifest.json` in the run directory. Record:
   - resolved arguments and config hash;
   - split JSON and initialization-checkpoint SHA-256;
   - recursive content manifests for skeleton, bone, motion, teacher-logit, and teacher-feature inputs;
   - Python, NumPy, PyTorch, CUDA, cuDNN, OS, GPU, seed, and deterministic settings.
8. Run the new tests until green.

## Task 3: Make best-model selection observable and safe

**Files**

- Modify: `src/student_model/distillation/recognition_kd.py`
- Modify: `src/student_model/distillation/processor.py`
- Modify: `tests/test_wlasl_reproducibility.py`

**Steps**

1. Make `show_topk()` return the numeric accuracy while preserving log output.
2. Store evaluation Top-1 in `epoch_info`.
3. Save `best_model_by_top1.pt` and `best_metrics.json` whenever Top-1 improves.
4. Add regression tests for metric propagation and best-checkpoint selection.
5. Keep the existing periodic epoch checkpoints unchanged.

## Task 4: Configure deterministic WLASL runs and verify the contract

**Files**

- Modify: `configs/student/st_gcn/wlasl2000/multi_stream.yaml`
- Modify: `configs/student/st_gcn/wlasl2000/train_multistream_hint.yaml`
- Create: `configs/student/st_gcn/wlasl2000/recover_from_37_10.yaml`
- Create: `scripts/run_wlasl_recovery_20260728.ps1`

**Steps**

1. Set explicit seed 42, deterministic CUDA, full input hashing, and per-epoch evaluation in the WLASL configs.
2. Add a deterministic recovery config initialized from the current epoch-40 37.10% model.
3. Add a script that validates every input, writes a run header, and runs candidates sequentially without overwriting completed outputs.
4. Run two CPU smoke jobs with the same seed and compare:
   - initialization state hash;
   - first shuffled sample IDs;
   - first augmented tensors;
   - first losses.
5. Confirm matching artifacts; stop if the contract fails.

## Task 5: Recover performance with a bounded evidence-driven search

**Files**

- Create: `src/student_model/tools/average_wlasl_checkpoints.py`
- Create: `tests/test_wlasl_checkpoint_average.py`
- Update: `scripts/run_wlasl_recovery_20260728.ps1`

**Steps**

1. Parse existing logs and identify the best current base/refinement checkpoints.
2. Test checkpoint averaging of the strongest nearby refinement checkpoints as a zero-training-cost candidate.
3. From the 37.10% epoch-40 checkpoint, screen short deterministic candidates with per-epoch evaluation:
   - CE/aux-only low-learning-rate refinement;
   - reduced KD and hint regularization;
   - checkpoint averaging of the best candidate epochs.
4. Promote only the strongest candidate; do not spend a full base-training budget on clearly inferior settings.
5. If a candidate reaches 38.28%, preserve it as `recovered_38_28_or_better.pt` with its complete manifest. Otherwise preserve the best observed result and exact next command.

## Task 6: Verification and handoff

**Steps**

1. Run focused tests for reproducibility and checkpoint averaging.
2. Run the existing WLASL-adjacent tests.
3. Verify manifests and hashes can be recomputed independently.
4. Report:
   - best Top-1 obtained;
   - exact checkpoint and log paths;
   - exact seed and input hashes;
   - experiments tried and their results;
   - any remaining statistically unavoidable variance.
