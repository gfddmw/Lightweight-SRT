# S2Net-Inspired Multi-Branch Distillation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the joint, bone, and motion ST-GCN branches from the same WLASL initialization with independent training-only feature projectors while retaining the proven CorrNet logits KD baseline.

**Architecture:** `MultiStreamSTGCN` exposes the three `[B,T,256]` branch sequences without changing its concatenated inference output. A `MultiBranchFeatureKDLoss` owns three independent `256→hidden→1024` projectors, temporally aligns each projected branch to the cached CorrNet feature sequence, and averages three cosine losses. The projectors live only in the training loss module, so exported CSLT model parameters and inference cost remain unchanged.

**Tech Stack:** Python, PyTorch, unittest/pytest, existing CorrNet offline cache and CSL-Daily training pipeline.

---

### Task 1: Expose Joint/Bone/Motion Sequences

**Files:**
- Modify: `src/student_model/architecture/multi_stream_stgcn.py`
- Modify: `src/student_model/architecture/cslt_model.py`
- Test: `tests/test_multibranch_kd.py`

- [ ] **Step 1: Write the failing model-output test**

```python
def test_cslt_model_exposes_named_branch_sequences():
    class DummyBranchEncoder(nn.Module):
        def forward_stream_features(self, joints, bones, motion):
            return {"joint": joints, "bone": bones, "motion": motion}

    model = CSLTModel(DummyBranchEncoder(), in_channels=6, out_channels=8, num_classes=5)
    branch = torch.randn(2, 4, 2)
    outputs = model(branch, branch + 1, branch + 2)
    assert set(outputs["branch_features"]) == {"joint", "bone", "motion"}
    assert outputs["encoder_feat"].shape == (2, 4, 6)
```

- [ ] **Step 2: Run the test and verify the missing branch API failure**

Run: `E:\python\python.exe -m pytest tests/test_multibranch_kd.py::MultiBranchFeatureOutputTest -q`

Expected: FAIL because `branch_features` is absent.

- [ ] **Step 3: Add the minimal branch API**

Add `MultiStreamSTGCN.forward_stream_features()` that performs each branch forward once and returns a named dictionary. In `CSLTModel.forward()`, use that method when present, concatenate in joint/bone/motion order for the existing temporal adapter, and include the dictionary in `output_dict`. Retain the legacy encoder fallback for test doubles and single-stream compatibility.

- [ ] **Step 4: Run the test and verify it passes**

Run: `E:\python\python.exe -m pytest tests/test_multibranch_kd.py::MultiBranchFeatureOutputTest -q`

Expected: PASS.

### Task 2: Implement Independent Projection Heads

**Files:**
- Modify: `src/student_model/architecture/logit_loss.py`
- Test: `tests/test_multibranch_kd.py`

- [ ] **Step 1: Write failing projector/loss tests**

```python
def test_three_projectors_receive_independent_gradients():
    objective = MultiBranchFeatureKDLoss(
        branch_dim=2, teacher_dim=4, projector_hidden_dim=3
    )
    branches = {
        name: torch.randn(2, 5, 2, requires_grad=True)
        for name in ("joint", "bone", "motion")
    }
    result = objective(
        branches,
        torch.randn(2, 3, 4),
        torch.tensor([5, 4]),
        torch.tensor([3, 2]),
    )
    result["total"].backward()
    assert set(result) == {"total", "joint", "bone", "motion"}
    assert all(branches[name].grad is not None for name in branches)
```

- [ ] **Step 2: Run and verify the missing-class failure**

Run: `E:\python\python.exe -m pytest tests/test_multibranch_kd.py::MultiBranchFeatureKDLossTest -q`

Expected: FAIL because `MultiBranchFeatureKDLoss` does not exist.

- [ ] **Step 3: Implement the minimal objective**

Create a `ModuleDict` with one existing `FeatureProjector` per named branch. Validate exact branch names, project each sequence to 1024 dimensions, apply the existing length-aware `SequenceFeatureKDLoss`, and return the arithmetic mean as `total` plus each component. Teacher features remain detached through the existing cosine loss.

- [ ] **Step 4: Integrate the objective into `MultiTaskLoss`**

Add the `multi_branch_cosine` feature-loss choice and return diagnostic keys `branch_feature_kd_joint`, `branch_feature_kd_bone`, and `branch_feature_kd_motion` without changing existing cosine or WLASL-hint behavior.

- [ ] **Step 5: Run the focused tests**

Run: `E:\python\python.exe -m pytest tests/test_multibranch_kd.py -q`

Expected: PASS.

### Task 3: Connect Training and Add a Controlled Recipe

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`

- [ ] **Step 1: Write failing CLI and recipe tests**

```python
def test_s2net_branch_recipe_is_a_single_controlled_change():
    recipe = train_cslt.get_distillation_recipe("s2net_branch_v1")
    assert recipe["kd_weight"] == 0.03
    assert recipe["feature_kd_weight"] == 0.005
    assert recipe["feature_kd_loss"] == "multi_branch_cosine"
    assert recipe["spatial_augment_probability"] == 0.0
```

Also require `--help` to expose `multi_branch_cosine`.

- [ ] **Step 2: Run and verify the recipe-choice failure**

Run: `E:\python\python.exe -m pytest tests/test_train_cslt.py::DistillationRecipeTest -q`

Expected: FAIL because `s2net_branch_v1` is absent.

- [ ] **Step 3: Add the recipe and feature routing**

Use fixed logits KD `0.03`, branch feature KD `0.005`, three-epoch feature warmup, no SP term, no skeleton spatial augmentation, and ten epochs. Route `outputs["branch_features"]` as a dictionary only for `multi_branch_cosine`; preserve tensor routing for existing losses. Pass projector hidden dimension into `MultiTaskLoss`.

- [ ] **Step 4: Add branch diagnostics and checkpoint metadata**

Log the three unweighted branch losses, include them in epoch checkpoints, save the training-only feature module as already done, and compute gradient alignment against encoder parameters.

- [ ] **Step 5: Run focused training tests**

Run: `E:\python\python.exe -m pytest tests/test_train_cslt.py tests/test_multibranch_kd.py -q`

Expected: PASS.

### Task 4: Verify the End-to-End Training Path

**Files:**
- No production-file changes expected.

- [ ] **Step 1: Run one-batch WLASL-initialized smoke training**

Run:

```powershell
& 'E:\python\python.exe' -u src/student_model/train_cslt.py `
  --distillation_recipe s2net_branch_v1 `
  --teacher_cache_root processed/csl_daily/corrnet_cache_v2_all_20260719 `
  --load_weights work_dir/recognition/wlasl2000/refine_v4_from_37/epoch50_model.pt `
  --work_dir work_dir/smoke_s2net_branch_v1_20260723 `
  --batch_size 1 --accumulation_steps 1 --num_workers 0 `
  --max_train_batches 1 --epochs 1 --fp16
```

Expected: complete strict cache validation, three branch losses, finite total loss, backward update, and checkpoint save.

- [ ] **Step 2: Run the complete test suite**

Run: `E:\python\python.exe -m pytest tests -q`

Expected: all tests pass with zero failures.

- [ ] **Step 3: Inspect training-only deployment boundary**

Load `best_model.pt` into `evaluate_cslt.py` and confirm no multi-branch projector keys are required by the inference model. Confirm the projector parameters are stored only in `best_feature_kd_module.pt` or epoch training checkpoints.

