# Legacy / Archived Scripts

This directory preserves historical PyTorch Lite (`.ptl`), early benchmark, and one-off reporting scripts from earlier iterations of Lightweight-SRT.

They are kept for reproducibility reference only. The active deployment pipeline uses pure **ONNX Runtime Mobile (XNNPACK INT8)**:

- Acoustic model export: [`scripts/deploy/fast_acoustic_onnx.py`](../deploy/fast_acoustic_onnx.py)
- GlossLM ONNX export: [`scripts/deploy/export_neural_gloss_lm_onnx.py`](../deploy/export_neural_gloss_lm_onnx.py)
- Bundled asset verification / download: [`scripts/deploy/fetch_mobile_assets.py`](../deploy/fetch_mobile_assets.py)
