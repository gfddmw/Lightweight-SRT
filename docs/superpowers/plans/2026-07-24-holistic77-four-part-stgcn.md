# Holistic 77-Point Four-Part ST-GCN Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a mobile-conscious 77-point CSL-Daily student path using upper body, both hands, and face, initialized from WLASL only for the hand encoders and trained first with CTC plus logits KD at weight 0.03.

**Architecture:** Keep the validated joint/bone/motion outer streams and their 768-dimensional concatenated output. Inside each stream, split `[B,C,T,77,1]` into body-9, left-hand-21, right-hand-21, and face-26 graphs; run left and right hands independently through one shared full-width WLASL-initialized hand ST-GCN, run body and face through lightweight randomly initialized ST-GCN branches, and fuse the four temporal features with learned softmax weights. Preserve the old hand-42 model and select the encoder from explicit layout metadata.

**Tech Stack:** Python 3.11, PyTorch, MediaPipe Holistic, NumPy, unittest/pytest.

---

### Task 1: Lock the 77-point data contract

**Files:**
- Modify: `tests/test_cslt_dataset.py`
- Modify: `src/common/datasets/cslt_dataset.py`
- Modify: `src/student_model/train_cslt.py`
- Modify: `src/student_model/evaluate_cslt.py`

- [ ] **Step 1: Write failing dataset tests**

Add tests that create a `[T,77,9]` skeleton under an override directory, assert the dataset loads it instead of the 42-point path stored in the global index, and assert an informative `ValueError` when `expected_num_points=77` receives 42 points.

- [ ] **Step 2: Run the dataset tests and confirm RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_cslt_dataset.py -q
```

Expected: failure because `CSLTDataset` does not yet accept `skeleton_dir` or `expected_num_points`.

- [ ] **Step 3: Implement the dataset override and validation**

Resolve a relative skeleton override against the project root, load `<skeleton_dir>/<vid>.npy`, require rank 3, nine joint/bone/motion channels, and the requested point count, while leaving the existing index path behavior unchanged by default.

- [ ] **Step 4: Add input preparation tests and implementation**

Test that `hand42` still returns `[B,C,T,21,2]`, while `holistic77` returns `[B,C,T,77,1]` unchanged and rejects mismatched point counts. Implement matching behavior in both training and evaluation input helpers.

- [ ] **Step 5: Run the focused tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_cslt_dataset.py tests/test_train_cslt.py tests/test_evaluate_cslt.py -q
```

Expected: all selected tests pass.

### Task 2: Extract MediaPipe Holistic 77-point skeletons

**Files:**
- Modify: `scripts/feature_extraction/extract_skeleton_csl_daily.py`
- Create: `tests/test_holistic77_extraction.py`

- [ ] **Step 1: Write failing extraction tests**

Assert the layout constants contain exactly 9 body, 21+21 hand, and 26 face landmarks; assert the parent array has length 77; and assert bone/motion generation preserves `[T,77,3]`.

- [ ] **Step 2: Run the extraction tests and confirm RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_holistic77_extraction.py -q
```

Expected: failure because the holistic77 constants and layout selection do not exist.

- [ ] **Step 3: Implement holistic77 extraction**

Select nine pose landmarks and 26 face landmarks from each Holistic result, concatenate them with the two 21-point hands, interpolate each part independently, compute bones from the fixed 77-node parent array, and retain the current 42-hand extraction as the default.

- [ ] **Step 4: Add CLI layout selection**

Add `--skeleton_layout {hand42,holistic77}` to single and batch modes, reject `full_frame` for holistic77, use a layout-specific checkpoint filename, and make inspection report per-part coverage.

- [ ] **Step 5: Run extraction tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_holistic77_extraction.py -q
```

Expected: all extraction tests pass without processing a real video.

### Task 3: Build the four-part graph encoder

**Files:**
- Modify: `src/student_model/architecture/utils/graph.py`
- Create: `src/student_model/architecture/four_part_stgcn.py`
- Create: `tests/test_four_part_stgcn.py`

- [ ] **Step 1: Write failing graph and encoder tests**

Test node counts and adjacency shapes for `mediapipe_hand`, `upper_body9`, and `face26`. Instantiate a tiny-channel four-part encoder, feed three `[B,3,T,77,1]` streams, and require named joint/bone/motion sequences whose concatenation has the configured output width.

- [ ] **Step 2: Run the architecture tests and confirm RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_four_part_stgcn.py -q
```

Expected: failure because the graph layouts and encoder do not exist.

- [ ] **Step 3: Implement graph layouts**

Add explicit upper-body and facial semantic edges while preserving `openpose` as a compatibility alias for the existing MediaPipe hand graph.

- [ ] **Step 4: Implement the part-aware stream**

Split the 77-point tensor by fixed slices, run left and right hands independently through a shared hand backbone, run body and face through lightweight backbones, verify equal temporal/output shapes, and fuse with four learned softmax weights.

- [ ] **Step 5: Implement the outer three-stream encoder**

Create independent part-aware joint, bone, and motion streams and return the same `{"joint","bone","motion"}` feature API consumed by `CSLTModel`, keeping its input width at 768 for the production channel configuration.

- [ ] **Step 6: Run architecture tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_four_part_stgcn.py -q
```

Expected: all architecture tests pass.

### Task 4: Transfer only WLASL hand weights

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`

- [ ] **Step 1: Write a failing partial-transfer test**

Build a source hand42 encoder checkpoint with known tensor values, load it into a holistic77 model, and assert only `joint/bone/motion -> hand_net` tensors change while body and face tensors remain at their original random initialization.

- [ ] **Step 2: Run the transfer test and confirm RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_train_cslt.py -k holistic77 -q
```

Expected: failure because the current loader maps only the old direct encoder key structure.

- [ ] **Step 3: Extend the loader**

For `FourPartMultiStreamSTGCN`, map WLASL `joint_net.*`, `bone_net.*`, and `motion_net.*` keys to the corresponding nested `hand_net.*` keys, skip classifiers and fusion weights, enforce shape equality, and report hand-only mapped tensor counts.

- [ ] **Step 4: Run the transfer test and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_train_cslt.py -k holistic77 -q
```

Expected: the hand-only transfer test passes.

### Task 5: Wire training and evaluation

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `src/student_model/evaluate_cslt.py`
- Modify: `tests/test_train_cslt.py`
- Modify: `tests/test_evaluate_cslt.py`

- [ ] **Step 1: Write failing CLI and metadata tests**

Require training help to expose `--skeleton_layout` and `--skeleton_dir`; require evaluation to support `auto`; and test that evaluation resolves holistic77 plus its skeleton directory from `run_metadata.json`.

- [ ] **Step 2: Run CLI tests and confirm RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_train_cslt.py tests/test_evaluate_cslt.py -q
```

Expected: failures for the missing layout controls.

- [ ] **Step 3: Implement training selection and metadata**

Construct `MultiStreamSTGCN` for hand42 and `FourPartMultiStreamSTGCN` for holistic77, pass the layout through every training/dev preparation call, persist layout and skeleton override in run metadata, and print total/trainable parameter counts.

- [ ] **Step 4: Implement evaluation auto-selection**

Read run metadata before dataset/model construction, resolve layout and skeleton directory, instantiate the matching encoder, and pass the layout through both reusable and CLI evaluation loops. Keep strict checkpoint loading within each selected architecture.

- [ ] **Step 5: Run CLI tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_train_cslt.py tests/test_evaluate_cslt.py -q
```

Expected: all selected tests pass.

### Task 6: Verify compatibility and provide runnable commands

**Files:**
- Verify: `tests/`
- Verify: `scripts/feature_extraction/extract_skeleton_csl_daily.py`
- Verify: `src/student_model/train_cslt.py`
- Verify: `src/student_model/evaluate_cslt.py`

- [ ] **Step 1: Run the complete project test suite**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests -q
```

Expected: all tests pass.

- [ ] **Step 2: Run CLI smoke checks**

Run:

```powershell
& 'E:\python\python.exe' scripts/feature_extraction/extract_skeleton_csl_daily.py --help
& 'E:\python\python.exe' src/student_model/train_cslt.py --help
& 'E:\python\python.exe' src/student_model/evaluate_cslt.py --help
```

Expected: exit code zero for every command.

- [ ] **Step 3: Run a CPU forward and parameter report**

Instantiate the production holistic77 encoder and `CSLTModel`, run a short random sequence through it, assert `[B,T/4,2005]` CTC output compatibility, and compare parameter count with the hand42 model.

- [ ] **Step 4: Review requirements**

Confirm the implementation supplies 77 points, four independent part signals, shared hand weights initialized from WLASL only, randomly initialized body/face branches, no mandatory C2ST/AuxCTC, logits KD 0.03 compatibility, and old hand42 evaluation compatibility.

