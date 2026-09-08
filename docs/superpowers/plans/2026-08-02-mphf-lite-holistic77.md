# MPHF-Lite Holistic77 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fixed, low-cost part-level hypergraph residual fusion to the existing holistic77 D3 model while preserving the old checkpoint's predictions at initialization.

**Architecture:** Reuse the already-computed D3 whole feature plus body, face, left-hand, and right-hand features as five hypergraph nodes. Project the shared 768-dimensional nodes to a 96-dimensional bottleneck, apply two fixed normalized hypergraph propagation layers over the four HyperSign meta-edges, pool the nodes, and add the projected correction through a zero-initialized scalar gate. Training-only part dropout never removes both hands; no skeleton branch is re-encoded.

**Tech Stack:** PyTorch, Python unittest/pytest, existing CSLT training/checkpoint/evaluation pipeline.

---

### Task 1: Specify MPHF-Lite behavior with failing tests

**Files:**
- Create: `tests/test_mphf_lite.py`

- [x] Test the exact five-node/four-edge incidence matrix and normalized propagation matrix.
- [x] Test that a zero residual gate returns the D3 whole feature bit-for-bit.
- [x] Test output shapes, gradient flow after opening the gate, and the parameter budget below 0.20M parameters for 768-to-96 fusion.
- [x] Test training part dropout and assert that left and right hands are never simultaneously absent.
- [x] Run `E:\python\python.exe -m pytest tests/test_mphf_lite.py -q` and verify failure because `mphf_lite.py` does not exist.

### Task 2: Implement the fixed hypergraph residual fusion

**Files:**
- Create: `src/student_model/architecture/mphf_lite.py`
- Modify: `src/student_model/architecture/cslt_model.py`
- Test: `tests/test_mphf_lite.py`

- [x] Implement the fixed HyperSign-inspired incidence matrix for `{whole,body,face}`, `{face,right,left}`, `{body,right,left}`, and `{whole,right,left}`.
- [x] Implement shared projection, two normalized HyperConv residual blocks, safe part dropout, pooling, output projection, and a zero-initialized scalar residual gate.
- [x] Add optional MPHF-Lite construction to `CSLTModel`; feed the fused feature into the existing temporal adapter and CTC head while retaining the original D3 feature for diagnostics.
- [x] Run the focused tests and verify they pass.

### Task 3: Integrate training, initialization, resume, and evaluation

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `src/student_model/evaluate_cslt.py`
- Modify: `tests/test_train_cslt.py`
- Modify: `tests/test_evaluate_cslt.py`

- [x] Add `--mphf_lite`, `--mphf_lite_bottleneck`, and `--mphf_lite_part_dropout` training arguments with holistic77-only validation.
- [x] Put MPHF-Lite parameters in the holistic77 new-parameter optimizer group and persist all three settings in run metadata/resume compatibility checks.
- [x] Allow `--load_model_checkpoint` to initialize only missing `mphf_lite.*` tensors while keeping all other model loading strict.
- [x] Auto-detect MPHF-Lite and its bottleneck width from evaluation checkpoint keys, using run metadata for dropout.
- [x] Run the train/evaluate focused tests and verify they pass.

### Task 4: Regression and cost verification

**Files:**
- Test: `tests/test_mphf_lite.py`
- Test: `tests/test_four_part_stgcn.py`
- Test: `tests/test_train_cslt.py`
- Test: `tests/test_evaluate_cslt.py`

- [x] Run the focused suite for the changed components.
- [x] Run `E:\python\python.exe -m pytest tests -q`.
- [x] Run a synthetic holistic77 forward/backward pass with MPHF-Lite enabled.
- [x] Report the measured parameter delta and provide D3-initialized train, resume, and calibrated dev-evaluation commands.
