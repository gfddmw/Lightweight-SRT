# Full C2ST Training Acceleration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve the current Full-C2ST and CTC path-posterior objectives while reducing per-batch training time and adding recoverable within-epoch checkpoints.

**Architecture:** Replace scalar Python dynamic-programming recurrences with vector state transitions, cache prefix-language contexts shared by both C2ST branches, and reduce beam pruning to one device-to-host synchronization per time step. Batch checkpoints are written only after optimizer steps and store the epoch-start sampler state plus the next batch index so the same epoch order can be reconstructed.

**Tech Stack:** Python 3.11, PyTorch 2.7, CUDA AMP, pytest.

---

### Task 1: Vectorize CTC path forward-backward

**Files:**
- Modify: `src/student_model/architecture/ctc_path_kd.py`
- Test: `tests/test_ctc_path_kd.py`

- [ ] **Step 1: Add a failing scalar-recurrence regression test**

Add a test which patches `_stack_logsumexp` to raise and verifies that
`ctc_forward_backward` still returns the same finite likelihood and normalized
posterior. This fails while the per-state scalar implementation is active.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
E:\python\python.exe -m pytest tests\test_ctc_path_kd.py -q
```

Expected: the new test fails from the patched scalar helper.

- [ ] **Step 3: Replace state loops with vector transitions**

For every time step, form stay, advance-one, and allowed advance-two vectors,
reduce the three transitions together, and add the state emission vector.
Apply the symmetric vector recurrence for beta. Keep the existing public return
type, impossible-alignment error, posterior normalization, and gradients.

- [ ] **Step 4: Verify numerical equivalence**

Run the focused tests and the representative CUDA benchmark. The likelihood,
posterior, repeated-label handling, and gradients must remain within existing
test tolerances.

### Task 2: Remove Full-C2ST prefix recomputation and beam sync storms

**Files:**
- Modify: `src/student_model/architecture/c2st.py`
- Test: `tests/test_c2st.py`

- [ ] **Step 1: Add a failing shared-prefix-cache test**

Wrap `_prefix_language_context`, run one calibrated forward pass, and assert
that each unique prefix is encoded once across time and across chunk/video
branches. The current implementation fails because it re-encodes prefixes for
every beam state at every frame.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
E:\python\python.exe -m pytest tests\test_c2st.py -q
```

- [ ] **Step 3: Implement exact cache and vector pruning**

Create one prefix-context cache per sample and pass it to both calibrated
branches. Construct the allowed-class tensor once. Replace Python sorting with
`torch.topk` over stacked candidate scores and convert only the final selected
indices to Python once per time step. Vectorize the teacher-forced conditional
transduction recurrence over prefix states.

- [ ] **Step 4: Verify loss and decoding behavior**

Run all C2ST tests. The brute-force likelihood, calibration mass, padding
invariance, gradients, and prefix-dependent decoded sequence must be unchanged.

### Task 3: Add optimizer-boundary batch checkpoints

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Test: `tests/test_train_cslt.py`

- [ ] **Step 1: Add failing checkpoint-position tests**

Test that a batch checkpoint stores `checkpoint_scope="batch"`, zero-based
`epoch_index`, `next_batch_index`, and the epoch-start DataLoader generator
state. Test that restore returns the same epoch plus the next batch, while
legacy epoch checkpoints still return the next epoch with batch zero.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```powershell
E:\python\python.exe -m pytest tests\test_train_cslt.py -q
```

- [ ] **Step 3: Implement safe batch checkpoint save/resume**

Add `--batch_checkpoint_interval` with default `0`. Require a positive interval
to be divisible by `--accumulation_steps`, save only after `optimizer.step()`,
and use atomic temporary-file replacement. On resume, reconstruct the same
epoch permutation from the stored epoch-start generator state, skip already
processed batches without model work, then continue at `next_batch_index`.

- [ ] **Step 4: Verify checkpoint round trip**

Run focused restore tests and a two-batch smoke that saves and reloads model,
C2ST, optimizer, scaler, RNG, epoch, and batch position.

### Task 4: Benchmark, verify, and restart

**Files:**
- Verify: `src/student_model/architecture/ctc_path_kd.py`
- Verify: `src/student_model/architecture/c2st.py`
- Verify: `src/student_model/train_cslt.py`

- [ ] **Step 1: Run the identical CUDA sidecar benchmark**

Baseline recorded before changes:

```text
Path-DP forward/backward: 2.5097 s
Full-C2ST forward/backward: 4.5584 s
```

Require numerical tests to pass and report measured post-change times without
claiming an unmeasured end-to-end speedup.

- [ ] **Step 2: Run complete verification**

Run:

```powershell
E:\python\python.exe -m pytest tests -q
E:\python\python.exe -m py_compile src\student_model\architecture\ctc_path_kd.py src\student_model\architecture\c2st.py src\student_model\train_cslt.py
```

- [ ] **Step 3: Start a bounded real-data speed smoke**

Start the same recipe with a fresh speed-smoke work directory and
`--max_train_batches 20`; compute measured seconds per batch from wall time.

- [ ] **Step 4: Restart formal training**

Only after the smoke is faster and finite, launch the original recipe with
`--batch_checkpoint_interval 512` in a fresh work directory and confirm that
the process reaches logged training batches.
