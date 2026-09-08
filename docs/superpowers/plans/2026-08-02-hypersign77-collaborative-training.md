# HyperSign-Inspired Holistic77 Collaborative Training Plan

**Goal:** Adapt the current lightweight holistic77/D3-residual model to use HyperSign-style part supervision and uncertainty-aware collaborative distillation without replacing its compact ST-GCN encoder.

**Architecture:** Compute body, left-hand, right-hand, and face features once per joint/bone/motion stream. Preserve the existing D3-anchored fused feature, expose modality-concatenated part features, attach independent training-only CTC heads, and distill an entropy-weighted consensus of the fused and part predictions back into all heads.

**Tech Stack:** PyTorch, Python unittest/pytest, existing CSLT training and checkpoint pipeline.

---

### Task 1: Expose reusable holistic77 part features

- Add failing tests for fused-stream and per-part feature shapes and CSLT output propagation.
- Refactor four-part fusion so part encoders run once.
- Preserve existing forward APIs and zero-gate D3 identity.

### Task 2: Implement uncertainty-aware collaborative distillation

- Add failing tests for identical-head zero loss, entropy-based confidence, padding masks, and gradient flow.
- Implement a numerically stable FP32 UACD loss with a detached consensus teacher.

### Task 3: Integrate HyperSign-style losses into training

- Add failing tests for construction of four part CTC outputs and CLI validation.
- Add CLI weights/temperatures, part auxiliary heads, averaged part CTC, and fused-plus-part UACD.
- Include new losses in logs, rolling checkpoints, resume statistics, and run metadata.

### Task 4: Verify and hand off

- Run focused unit tests, CLI help/smoke checks, and the broader relevant test suite.
- Provide a conservative D3-initialized holistic77 training command and explain the intended tuning order.
