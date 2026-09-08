# CorrNet+ Teacher Cache Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce the official CSL-Daily CorrNet+ teacher locally, export auditable 1024-D features and 2001-class CTC logits, and make the resulting cache directly consumable by the existing full C2ST path-KD training recipe.

**Architecture:** Keep the official CorrNet+ repository pinned and unmodified under `src/teacher_model/CorrNet_Plus`. Add a repository-owned adapter that reproduces official 256-resize/224-center-crop preprocessing and `K5-P2-K5-P2` replicate padding, while bypassing the optional native `ctcdecode` dependency during logit extraction. Reuse the immutable cache manifest and quality-gate infrastructure, but make extraction and validation select the teacher architecture explicitly.

**Tech Stack:** Python 3.11, PyTorch 2.7, OpenCV, NumPy, pytest, official CorrNet+ PyTorch source.

---

### Task 1: Acquire and pin official resources

**Files:**
- Create: `src/teacher_model/CorrNet_Plus/`
- Create: `weights/teacher/corrnet_plus_csl_daily_dev_28_60.pt`

- [ ] **Step 1: Clone the official repository**

```powershell
git clone https://github.com/hulianyuyy/CorrNet_Plus.git src\teacher_model\CorrNet_Plus
git -C src\teacher_model\CorrNet_Plus checkout f58b4ede6aa463ce95e0c4e8f34629873d5ecef3
```

- [ ] **Step 2: Verify the pinned source**

```powershell
git -C src\teacher_model\CorrNet_Plus rev-parse HEAD
```

Expected: `f58b4ede6aa463ce95e0c4e8f34629873d5ecef3`.

- [ ] **Step 3: Download the official CSL-Daily checkpoint**

Download Google Drive file ID `1Ve_uzEB1teTmebuQ1XAMFQ0UV0EVEGyM` to:

```text
weights/teacher/corrnet_plus_csl_daily_dev_28_60.pt
```

- [ ] **Step 4: Record checkpoint integrity and inspect its schema**

```powershell
Get-FileHash weights\teacher\corrnet_plus_csl_daily_dev_28_60.pt -Algorithm SHA256
E:\python\python.exe -c "import torch; x=torch.load(r'weights\teacher\corrnet_plus_csl_daily_dev_28_60.pt', map_location='cpu', weights_only=False); print(x.keys()); print(len(x['model_state_dict']))"
```

Expected: a non-empty SHA256 and a checkpoint containing `model_state_dict`.

### Task 2: Specify official preprocessing and temporal padding

**Files:**
- Create: `tests/test_corrnet_plus_teacher.py`
- Create: `src/common/corrnet_plus_teacher.py`

- [ ] **Step 1: Write failing preprocessing tests**

```python
def test_preprocess_frame_resizes_to_256_then_center_crops_224():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(400, dtype=np.uint16)[None, :] % 256
    actual = preprocess_bgr_frame(frame)
    resized = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
    expected = cv2.cvtColor(resized[16:240, 16:240], cv2.COLOR_BGR2RGB)
    assert actual.shape == (224, 224, 3)
    np.testing.assert_array_equal(actual, expected)
```

- [ ] **Step 2: Run the test and confirm RED**

```powershell
E:\python\python.exe -m pytest tests\test_corrnet_plus_teacher.py -q
```

Expected: import failure because `src.common.corrnet_plus_teacher` does not exist.

- [ ] **Step 3: Implement official frame preprocessing**

Implement `preprocess_bgr_frame(frame)` as:

```python
resized = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
cropped = resized[16:240, 16:240]
return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
```

- [ ] **Step 4: Add failing padding tests**

```python
@pytest.mark.parametrize(
    ("frame_count", "left", "right", "padded", "output"),
    [(1, 6, 9, 16, 1), (4, 6, 6, 16, 1), (5, 6, 9, 20, 2), (168, 6, 6, 180, 42)],
)
def test_conv_type_2_padding_matches_official_collate(
    frame_count, left, right, padded, output
):
    spec = temporal_padding_spec(frame_count)
    assert (spec.left, spec.right, spec.padded_length, spec.output_length) == (
        left, right, padded, output
    )
```

- [ ] **Step 5: Run the padding test and confirm RED**

Expected: failure because `temporal_padding_spec` does not exist.

- [ ] **Step 6: Implement padding and endpoint replication**

Implement the official `K5-P2-K5-P2` left padding calculation, round the unpadded length up to a multiple of total stride four, and replicate the first/last frames.

- [ ] **Step 7: Run the focused tests and confirm GREEN**

```powershell
E:\python\python.exe -m pytest tests\test_corrnet_plus_teacher.py -q
```

Expected: all preprocessing and padding tests pass.

### Task 3: Implement dependency-safe CorrNet+ inference

**Files:**
- Modify: `tests/test_corrnet_plus_teacher.py`
- Modify: `src/common/corrnet_plus_teacher.py`

- [ ] **Step 1: Write failing source and checkpoint validation tests**

Tests must prove that:

```python
resolve_corrnet_plus_root(project_root)
```

rejects a missing source tree, and that `validate_corrnet_plus_checkpoint` rejects a mapping without `model_state_dict`.

- [ ] **Step 2: Run the focused tests and confirm RED**

Expected: missing validation functions.

- [ ] **Step 3: Implement isolated official-source import**

Insert only `CorrNet_Plus_CSLR` into `sys.path`, install a process-local no-op `ctcdecode.CTCBeamDecoder` compatibility module when the native extension is absent, import `SLRModel`, and replace `model.decoder` with a no-op decoder after construction. Do not edit files inside the pinned official checkout.

- [ ] **Step 4: Implement strict model loading and inference**

Construct the official model with `num_classes=2001`, `resnet18`, `conv_type=2`, `hidden_size=1024`, `use_bn=True`, shared normalized classifier, and the official CSL-Daily gloss dictionary. Strict-load `model_state_dict`, set evaluation mode, capture `temporal_model["predictions"]`, and return:

```python
{
    "features": np.ndarray[T, 1024],
    "logits": np.ndarray[T, 2001],
    "frame_count": int,
    "teacher_length": int,
}
```

- [ ] **Step 5: Add and pass tests for output validation**

Use a lightweight fake model to prove that invalid feature/logit ranks, dimensions, time disagreement, and non-finite values are rejected.

### Task 4: Add CorrNet+ cache extraction

**Files:**
- Create: `tests/test_corrnet_plus_cache_cli.py`
- Create: `scripts/feature_extraction/extract_corrnet_plus_teacher_features.py`
- Modify: `src/common/teacher_cache.py`

- [ ] **Step 1: Write failing CLI/manifest tests**

Tests must assert that the parser exposes `--output-root`, `--checkpoint`, `--gloss-dict`, `--subset`, `--limit`, and `--device`, and that the manifest records:

```json
{
  "teacher": {
    "family": "CorrNet+",
    "source_commit": "f58b4ede6aa463ce95e0c4e8f34629873d5ecef3"
  },
  "preprocessing": {
    "resize": [256, 256],
    "crop": [224, 224],
    "temporal_padding": "official_conv_type_2_replicate"
  }
}
```

- [ ] **Step 2: Run the focused tests and confirm RED**

Expected: extraction module or metadata helper is missing.

- [ ] **Step 3: Implement immutable cache extraction**

Reuse `create_fresh_cache`, `atomic_save_npy`, `atomic_write_json`, and `build_manifest`; write `features/<sample>.npy`, `logits/<sample>.npy`, exact `teacher_length`, shapes, source commit, checkpoint SHA256, gloss dictionary SHA256, and the invoked command.

- [ ] **Step 4: Run the focused tests and confirm GREEN**

```powershell
E:\python\python.exe -m pytest tests\test_corrnet_plus_cache_cli.py tests\test_teacher_cache.py -q
```

### Task 5: Extend cache validation and execute a real smoke test

**Files:**
- Modify: `tests/test_corrnet_plus_cache_cli.py`
- Modify: `scripts/evaluation/validate_teacher_cache.py`

- [ ] **Step 1: Write a failing teacher-selection test**

Verify that `--teacher-arch corrnet_plus` selects `CorrNetPlusRunner` for online pilot comparison and preserves the original `corrnet` path.

- [ ] **Step 2: Run the test and confirm RED**

Expected: parser rejects `corrnet_plus`.

- [ ] **Step 3: Implement lazy runner selection**

Add:

```text
--teacher-arch {corrnet,corrnet_plus}
```

Lazy-import the chosen runner so the two upstream projects' global `slr_network`, `utils`, and `modules` names never coexist during one validation process.

- [ ] **Step 4: Run a real one-video model smoke test**

Load the official checkpoint, infer `S000000_P0000_T00.mp4`, and verify strict checkpoint loading, finite `[T,2001]` logits, finite `[T,1024]` features, and matching teacher length.

- [ ] **Step 5: Extract and validate a fresh pilot cache**

```powershell
E:\python\python.exe scripts\feature_extraction\extract_corrnet_plus_teacher_features.py `
  --output-root processed\csl_daily\corrnet_plus_cache_v1_pilot30_20260727 `
  --checkpoint weights\teacher\corrnet_plus_csl_daily_dev_28_60.pt `
  --subset dev `
  --limit 30 `
  --device cuda

E:\python\python.exe scripts\evaluation\validate_teacher_cache.py `
  --cache-root processed\csl_daily\corrnet_plus_cache_v1_pilot30_20260727 `
  --teacher-arch corrnet_plus `
  --mode pilot `
  --pilot-count 30 `
  --device cuda
```

Expected: online/cache comparison passes with maximum absolute difference no greater than `1e-4`.

### Task 6: Full verification and handoff

**Files:**
- Modify only if verification exposes a regression.

- [ ] **Step 1: Run the complete unit suite**

```powershell
E:\python\python.exe -m pytest tests -q
```

Expected: zero failures.

- [ ] **Step 2: Compile changed Python files**

```powershell
E:\python\python.exe -m py_compile `
  src\common\corrnet_plus_teacher.py `
  scripts\feature_extraction\extract_corrnet_plus_teacher_features.py `
  scripts\evaluation\validate_teacher_cache.py
```

Expected: exit code `0`.

- [ ] **Step 3: Verify resources and repository diff**

```powershell
git -C src\teacher_model\CorrNet_Plus rev-parse HEAD
Get-FileHash weights\teacher\corrnet_plus_csl_daily_dev_28_60.pt -Algorithm SHA256
git status --short
```

- [ ] **Step 4: Provide the full extraction command**

```powershell
E:\python\python.exe scripts\feature_extraction\extract_corrnet_plus_teacher_features.py `
  --output-root processed\csl_daily\corrnet_plus_cache_v1_all_20260727 `
  --checkpoint weights\teacher\corrnet_plus_csl_daily_dev_28_60.pt `
  --subset all `
  --device cuda
```

After extraction, run full-dev validation with `--teacher-arch corrnet_plus --mode full-dev --max-greedy-wer 30 --max-beam-wer 30` before using the cache for KD.
