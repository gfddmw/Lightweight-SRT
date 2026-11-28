# Gloss Student Accuracy and Latency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Execute inline; preserve existing experiments and deployed assets. Steps use checkbox syntax for tracking.

**Goal:** Improve the gloss student on complete CSL-Daily Dev while reducing measured inference latency; first accuracy milestone WER <35%, followed by ≤30%. These are targets, not current results.

**Architecture:** Keep the current holistic77 Lite deployment as the control. Establish its actual deployed-runtime baseline, then evaluate the retained hand42 anchor and a 512-dimensional temporal/CTC head as separate candidates. Apply training and compression one change at a time; change the Android model only after accuracy, runtime compatibility, and device latency are verified.

**Tech Stack:** PyTorch training, isolated PyTorch Lite 1.13.1 exporter/runtime, CTC prefix beam, Android Kotlin and existing evaluation contracts.

## Scope and verified starting point

- User priority on 2026-11-03: student gloss recognition accuracy and lower latency. Chinese sentence model expansion is secondary to this stage.
- Deployed control: `android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl`, SHA256 `fbbe4c395a075cf264b3071c81e2c4711baca1f8f9456fd7056987022f563d86`, 79,094,184 bytes; archived architecture count 19,684,769 parameters.
- Historical raw77 source-checkpoint FP32 Dev/batch8: WER 38.982014%, S=1931, D=1031, I=224. Manifest WER 38.700600% used historical hand overlay/batch4. Neither is a fresh actual Lite full-Dev result.
- Hand42 anchor: 15,231,674 parameters; original full-Dev WER 38.627187%. Its separate time-augmentation experiment reached 38.455891%. This is a different input protocol, not an improvement already deployed to Android.
- Current training and export builders hardcode 768→1024. Existing architecture can construct narrower candidates, but the CLI, checkpoint architecture metadata, strict loading and export contract must be extended together before training such a candidate.
- Prior plain CTC continuation and auxiliary CTC did not improve the retained anchor. Avoid repeating these unchanged recipes.
- New desktop microbenchmark uses real Dev prefixes at T=32/96/160, threads=1/2/4, three input IDs per length, five timed repetitions per ID after three forward warmups. It is a cost probe, not sentence accuracy or Android latency.

## Task 1: Freeze and inspect the baseline

**Files:** `output/student-recognition-focus-20261103/benchmark_deployed.py`, `desktop-lite-cost.json`, `historical-errors.json`; reuse `docs/csl-daily-baseline-cost-ledger.md`.

- [x] Check deployed asset against manifest digest and byte count; inspect historical protocols and completed training summaries.
- [x] Recompute archived full-Dev edit counts from token sequences and check 1,077 unique sentences / 8,173 reference tokens. Keep historical/source-checkpoint labels explicit.
- [x] Execute the current actual Lite model cost probe; retain each measurement, input/source hashes, environment and limitations.
- [x] Check ADB device inventory; no connected device on this run. Leave phone timings unknown.

Reproduction (run script in a new dated directory because existing results are protected):

```powershell
.tools/python310/python.exe -X utf8 output/student-recognition-focus-20261103/benchmark_deployed.py
```

## Task 2: Establish an actual deployed-runtime accuracy control

**Files:** `scripts/evaluation/profile_cslt_edge_candidate.py`, `src/student_model/evaluation/error_analysis.py`, `tests/evaluation/test_profile_cslt_edge_candidate.py`; extend the existing ledger without modifying its historical records.

- [ ] Add a separately named actual-Lite raw77/batch1 evaluation, using every complete Dev input without the timing probe's cropping. Freeze manifest decoder beam10/topk12/temperature1.9/blankbias−0.16, labels, IDs, input hashes and runtime.
- [ ] Save all hypotheses, S/D/I, complete coverage, per-length timing, and paired source/Lite token changes. The historical source-checkpoint WER must remain separate.
- [ ] Add meaningful coverage/protocol tests: missing ID, duplicate ID, wrong reference and changed input layout must fail rather than generate a comparable score.

Existing regression command:

```powershell
E:/python/python.exe -m pytest tests/evaluation/test_profile_cslt_edge_candidate.py tests/evaluation/test_cslt_edge_candidate.py tests/test_cslt_error_analysis.py -q
```

## Task 3: First smaller candidate, preserve accuracy before further compression

**Files:** `src/student_model/train_cslt.py`, `src/student_model/architecture/cslt_model.py`, `scripts/deploy/export_for_android.py`, `scripts/deploy/csl_daily_contract.py`, `tests/test_train_cslt.py`, `tests/deploy/test_export_csl_daily_android.py`, `tests/deploy/test_csl_daily_contract.py`.

- [ ] Extend architecture metadata and construction explicitly for encoder channel configuration and adapter channels, preserving defaults and old-checkpoint behavior. Reject incompatible architecture on strict resume; warm-start copies only named shape-compatible layers and reports reinitialized parameters.
- [ ] Use the hand42 retained model as a separate candidate family: first retain encoder width and reduce the temporal/CTC width 1024→512 (historically instantiated parameter count 12,237,498). New head weights require training; do not report this untrained structure as a functioning improvement.
- [ ] Warm up the new head with encoder and its BN statistics frozen, then jointly fine-tune at low learning rate. Retain the epoch-zero anchor and equal-budget old-width control; freeze configuration before observing Dev results.
- [ ] Validate finite gradients and variable T=32/96/160/256/400 exports before expensive training. Save independent candidate files and metadata, never overwrite current Android assets during exploration.
- [ ] Compare complete-Dev WER, error categories and actual Lite cost under matching input protocols. Do not infer speed from parameter counts.

Run the three existing test files named above after construction/export changes. Detailed model/experiment boundaries remain in `2026-10-15-csl-daily-edge-wer-roadmap.md`, Tasks 3 and 5; this focus plan changes priority, not historical outcomes.

## Task 4: Improve accuracy with an attributable experiment

**Files:** `src/student_model/train_cslt.py`, `src/common/datasets/cslt_dataset.py`, existing teacher-cache/CTC loss modules, plus corresponding tests.

- [ ] Audit frequent substitutions and omissions against Train examples and keypoint quality. Archived Dev confusions prioritize diagnosis, not generation of extra training labels from Dev answers.
- [ ] Preserve full action sequences and repeated-gloss CTC feasibility in time augmentation. Use a clean baseline and time augmentation as the first documented control; extra training alone is not a claimed remedy.
- [ ] Before another KD run, audit teacher target vocabulary and time alignment; compare one training-only supervision change against an equal-budget CTC control. Existing unsuccessful fixed-frame/window/auxiliary recipes are not evidence of future gains.
- [ ] Only if the 512-head candidate retains accuracy, evaluate the existing 0.75-width architecture (historically instantiated 7,729,194 parameters) with retained stronger model supervision. It is not yet a trained candidate.

## Task 5: Deployment selection and phone acceptance

- [ ] Evaluate train-calibrated quantization separately; enforce complete-Dev degradation ≤0.3 percentage points relative to its corresponding floating candidate. Verify actual operator support and timing; smaller files alone do not satisfy latency acceptance.
- [ ] Initial desktop screening target: ≥30% lower measured forward+decode P95 than the matching control, with no material WER regression. This relative screen is a proposed experiment criterion; it does not substitute for the absolute phone gates.
- [ ] Final first-stage targets from the existing roadmap: complete Dev WER <35%; phone warm batch1 forward+decode P95 ≤250ms at T=96 and ≤350ms at T=160; final output P95 ≤1,200ms measured from the last effective sign frame. Report sentence generation separately and in the complete flow.
- [ ] On one identified phone, measure camera extraction, recognition, Kotlin CTC decode, endpoint wait, queue, sentence generation and UI, plus sustained thermal behavior. Maintain independent hardware/run hashes and raw traces.
- [ ] Freeze the selected scheme before final Test; keep the same gist evaluation policy as a downstream check. A lower WER does not automatically certify correct Chinese sentence meaning.

The current phase establishes priorities and measured baseline cost only. No new student training, compression result or Android speedup is claimed by this document.
