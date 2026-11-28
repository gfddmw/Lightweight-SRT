# Offline Gloss-to-Chinese Training and Android Deployment

**Goal:** Train an actual compact gloss-to-Chinese model using CSL-Daily Train pairs, select on Dev, export to the existing Android Lite runtime, and deliver an APK whose sentence generation runs offline.

**Architecture:** A small attention-based encoder-decoder consumes recognized gloss tokens and generates Chinese characters. Training uses paired gloss/Chinese data and modest input corruption on Train only. Export bundles tokenization metadata and a scripted, bounded autoregressive generator in PyTorch Lite 1.13.1; Android keeps the existing camera/CTC pipeline and ordered sentence controller, replacing the default online sentence generator with a local implementation.

**Tech stack:** Existing PyTorch 2.7 CUDA training environment, project-local PyTorch 1.13.1 CPU exporter, Kotlin/PyTorch Android Lite, JUnit, Python unittest.

## Constraints

- Existing GPU work already occupies roughly 4.5 GB of the 8 GB GPU. Do not stop other processes. Keep this training job small and monitor memory; use a bounded model and batch size.
- Do not install or replace the shared PyTorch environment. No pretrained model download is necessary for this small task-specific baseline.
- Train: 18,401 pairs; Dev: 1,077; Test: 1,176. Choose checkpoints on Dev only; do not insert evaluated Test answers into training, retrieval, or prompts.
- Preserve original CTC model/checkpoints, private online APK and its credentials. The new offline package must not include API credentials or issue sentence-generation network calls.
- Do not promise an accuracy improvement before measuring it. Identify desktop timing and sample semantic reviews separately from phone evidence.

## Work

- [x] Add data/tokenization/model/export tests first; validate Train-only target vocabulary, special tokens, sequence bounds and deterministic greedy generation.
- [x] Implement a compact bidirectional GRU encoder with masked additive attention and a GRU decoder; keep total parameters in the low millions. Record config, dataset hashes, seed and vocabulary coverage.
- [x] Train on CUDA with teacher forcing, label smoothing, gradient clipping and Train-only gloss corruption. Save resumable checkpoints and per-epoch logs. Use Dev character BLEU/ROUGE and exact match to select the final checkpoint; retain a trained model, not a random initialized artifact.
- [x] Export selected weights using PyTorch 1.13.1. Validate same-input output token parity and benchmark warm CPU generation. Package model/vocabulary manifests with SHA-256 and training/Dev provenance.
- [x] Add local sentence tokenizer/generator and Kotlin tokenizer tests; make it the default in SentenceTranslationViewModel. Retain online mode only as an explicitly selectable option, not a silent fallback. Update visible settings/status text for the offline default.
- [x] Evaluate the frozen local generator on a small fixed Test comparison and the previously used recognized gloss inputs, without tuning on those answers. State limits of semantic judgment and remaining recognition errors.
- [x] Build and verify a credential-free offline APK. Check no bootstrap secret is packaged; deliver weights, training/evaluation records, configuration guide and APK.

## Completion evidence

Require an actual completed training run, a Dev-selected checkpoint, export/runtime parity, passing relevant local software checks, and a signed APK containing the selected offline model. If quality is weak, report measured results and limitations rather than asserting that a local model automatically improves semantics.

Completed 2026-10-31: 40 epochs / 1125.07 seconds, 3,532,858 parameters, selected epoch 35. Full Dev selected width-4 beam decoding (normalized BLEU-4 19.76 versus greedy 18.22). Actual Lite 1.13.1 matched all 24 training-runtime Dev token fixtures. 154 Android JVM and 8 Python model tests passed; main and device-test APKs built. Signed main APK verified, asset hashes/CRC and unchanged CTC verified, no API bootstrap resource. Delivery: `deliverables/android-offline-sentences-20261031/`.

Same frozen 100-Test comparison: desktop generation mean 16.39 ms on recognized gloss, 22.99 ms on gold gloss. Assistant semantic review 14 correct (4 borderline), 22 partial, 64 incorrect; conservative correct 10. Quality has not improved over the earlier online review. No phone connected: no real device installation, camera, UI, TTS or phone-latency validation claimed. This is an offline research prototype.
