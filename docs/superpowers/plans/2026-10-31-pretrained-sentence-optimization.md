# Pretrained Chinese Sentence Optimization Implementation Plan

> **For agentic workers:** Use subagent-driven development for the independent recognition-cache, critical-fact metrics, and Android evidence tasks. The controller implements the pretrained trainer/export/runtime integration and verifies all changes.

**Goal:** Fine-tune Chinese T5-small on Train-only clean/real-recognizer pairs, preserve critical facts, select on Dev with explicit quality/coverage metrics, and deliver a verified offline Android package with the frozen selected model.

**Architecture:** Preserve the previous GRU delivery and CTC checkpoint. Pin the UER Chinese T5-small repository revision `17b148003055516673e35e99aa367e4a5f3fdd5c`. Use its original WordPiece vocabulary, explicit decoder start 101, EOS 102 and pad 0. Train on clean gloss plus cached Train CTC hypotheses; carry up to three scored hypotheses into generation. A portable cached T5 implementation exports to the existing Lite 1.13.1 runtime. Critical-fact guards reject ambiguous/altered numbers, negation, people and time, with rejected samples counted as failures/abstentions rather than hidden accuracy gains.

**Tech Stack:** Existing PyTorch 2.7 CUDA, project-local pinned Transformers 4.26.1, PyTorch 1.13.1 exporter, Kotlin Android Lite, Python unittest/JUnit.

**Workspace:** Continue the existing `codex/android-front-end-alignment-optimization` branch because the previous Android feature is uncommitted and required by this work. Do not create a clean checkout that loses it, revert unrelated changes, commit unrelated files, stop other training processes, or modify the shared Python environment. Use separate pretrained/work/output/delivery directories. No paid API calls.

## Task 1 — Pin dependencies/model and establish data interfaces (controller)

- [x] Download and hash the pinned config, original vocabulary and checkpoint into `pretrained/chinese_t5_small_17b1480/`; install dependencies under `.tools/sentence-training-libs/`, not the shared environment.
- [x] Add `src/common/sentence_training_data.py` and `tests/test_sentence_training_data.py` for Train/Dev split enforcement, group-safe clean/noisy mixing, source formatting and target EOS handling. Test: a cache row marked Test must fail; a target must be characters/WordPieces plus 102, not contain a spurious leading CLS target.
- [x] Source contract: `手语译文：` followed by gloss words separated by ` [unused1] `; up to two additional candidate sequences preceded by ` [unused2] `; when candidates exist add one confidence-class marker `[unused3]` (high), `[unused4]` (medium), `[unused5]` (low), based on primary relative weight. Reserve complete primary input, discard optional alternatives if they exceed the length bound. Labels are reference Chinese without encoder-special tokens, terminated by SEP/EOS 102.

## Task 2 — Actual CTC hypothesis cache (recognition worker)

- [x] Add `scripts/feature_extraction/cache_sentence_recognition.py` and `tests/test_sentence_recognition_cache.py`.
- [x] Select one representative per distinct Train gloss/text pair, and a fixed representative 256-example recognized Dev subset (clean Dev retains all 1077 examples). Never include Test. Use existing holistic77 features and unchanged deployed PTL/calibration. Return up to three prefix-beam hypotheses with token IDs, log score, and relative weights normalized over returned hypotheses; retain existing geometric confidence as an uncalibrated score.
- [x] Record dataset/model/vocab/feature hashes, runtime, selection IDs and timing. Save resumable incremental records atomically with a completion marker. Train and Dev output are separate. Record that Train recognition is in-sample, not out-of-fold, and audit noise WER instead of claiming independent noise coverage.
- [x] Run a resource-bounded real extraction; smoke-test GPU compatibility and compare a small Dev subset to the Android-matched CPU runtime. Limit GPU allocation; finish the pilot cache before pilot training; finish the full Train cache before the full-noise follow-up, with bounded coexistence during extraction.

## Task 3 — Critical-fact evaluation and guard (semantic worker)

- [x] Add `src/student_model/evaluation/sentence_semantics.py`, its Python tests and invented cross-language cases under `data/contracts/sentence-critical-cases.json`.
- [x] Add `android/.../ml/CriticalSentenceGuard.kt` and JVM tests. API: `validate(gloss: String, sentence: String, alternatives: List<Pair<String, Float>> = emptyList()): CriticalGuardFailure?`, enum values `AmbiguousRecognition`, `ChangedCriticalMeaning`.
- [x] Expose `extract_critical_facts(text, gloss=False)` and `score_critical_facts(references, hypotheses)`. Normalize Chinese/Arabic numbers, equivalent negation/person/time forms, and negation scope; report category precision/recall and critical exact rate. Document lexical limitations; these metrics are not semantic correctness rates. Guard checks only high-confidence explicit facts, not guessed facts, and flags close candidate disagreements on critical facts.
- [x] Validate invented cases: `我 4 岁`→`我四岁。` accepted, `我五岁。` rejected; `不 一直 上网`→`不能一直上网。` accepted, `不能上网。` rejected; pronoun/time changes rejected. Ambiguous age alternatives cause a retry notice. Preserve reasonable Chinese paraphrases without requiring exact string match.

## Task 4 — Android recognition evidence (Android worker)

- [x] Extend `CtcPrefixBeamDecoder.kt`, `LightweightTranslator.kt` to retain top-three candidates and approximate relative weights. Keep existing best-text/confidence behavior backward compatible.
- [x] Add `SentenceRecognition`/`RecognitionAlternative` evidence types. Extend `SentenceGenerator` with a default evidence overload while keeping its current single abstract string method; extend controller entries/submit and final-recognition FIFO to carry evidence without retaining logits.
- [x] Update `SentenceTranslationViewModel` routing to forward evidence to local generation, retain explicit online opt-in, and keep rotation/clear/retry ordering. Controller-generated unsafe/ambiguous failures must not append or speak Chinese.
- [x] Add failure enum/UI strings for ambiguous recognition and changed critical meaning. Verify evidence survives queue/retry and old string-only generator tests still pass. Do not edit `LocalSentenceGenerator.kt` (controller owns it), model assets or source tokenizer.

## Task 5 — Actual pretrained fine-tuning (controller)

- [x] Add `scripts/train/finetune_chinese_sentence_t5.py` with clean/noisy Train mixture, weighted loss on explicit critical facts, bounded GPU memory, resumable checkpoints and per-epoch Dev results. Use cache completion/hash validation and no Test examples.
- [x] Train the real downloaded checkpoint, not random weights. Select only on Dev using both textual quality and reference critical-fact preservation; separately report clean-Dev and recognized-Dev, accepted coverage and failure-inclusive scores. Do not equate these automatic proxies with human semantic accuracy.
- [x] Freeze selected checkpoint and decoding/guard policy before any final Test comparison. Retain previous baseline weights/APK unchanged.

## Task 6 — Portable T5 and deployment (controller)

- [x] Add `src/student_model/architecture/mobile_chinese_t5.py` and tests comparing teacher-forced logits, relative position bias, cache steps and generated tokens against Hugging Face on multiple input/prefix lengths.
- [x] Add `scripts/deploy/export_chinese_sentence_t5.py`: load selected weights/config, export bounded cached generation using Lite 1.13.1, verify actual Lite output and cross-runtime fixture parity, hash all production assets and benchmark actual frozen model. Quantization is adopted only if Dev quality checks justify it; otherwise ship the verified float model.
- [x] Add training-compatible Kotlin WordPiece/source tokenizer with golden fixture tests, update local generator to use new manifest/token IDs/evidence and critical guard, without silent online fallback.
- [x] Run relevant Python/JVM checks, build/sign/verify the key-free offline APK and device-test APK. No device-connected test claims unless an actual device is present.

## Task 7 — Frozen comparison and delivery (controller)

- [x] After selection/export are frozen, evaluate the same previous 100 Test clips once with real recognized and gold gloss. Report critical errors, all-sample quality, guard rejection coverage, model latency and limits of assistant semantic review; never feed these Test results back into training or selection.
- [x] Deliver APK, selected trained weights, model/data/selection manifests, configuration guide and an honest comparison against the previous offline baseline. Completion requires actual training, verified export, passing relevant checks and a concrete artifact; a running background training job is not completion.

## Validation commands

```powershell
E:\python\python.exe -m unittest discover -s tests -p test_sentence_training_data.py -v
E:\python\python.exe -m unittest discover -s tests -p test_sentence_recognition_cache.py -v
E:\python\python.exe -m unittest discover -s tests -p test_sentence_semantics.py -v
E:\python\python.exe -m unittest discover -s tests -p test_mobile_chinese_t5.py -v
```

Android: run `:app:testHolisticCanaryDebugUnitTest`, then `:app:assembleHolisticCanaryDebug` and `:app:assembleHolisticCanaryDebugAndroidTest`; verify packaged hashes, absence of private bootstrap, unchanged CTC and APK signature. Inspect every exit code and report genuine device limitations.

## Completion evidence — 2026-11-02

All implementation and delivery tasks completed. Final full-noise training completed 4 epochs after 6 clean and 6 pilot-noise epochs. Full Train cache:6595; fixed noisy Dev:256; clean Dev:1077. Dev-only policy selects full-noise epoch4, best-only generation, INT8 beam4. Top3 remains available to the guard.

Final assets SHA256 48b017878c32d3549820ff576164ded62c91adc399bdd0b6421f83ee3e197e8a. Freeze marker output/chinese-t5-final-freeze-20261031.json predates Test access. Test100 primary recognition matches baseline100/100. Python60 and JVM173 tests pass; main/float-backup/device-test APK builds pass; main and backup signatures, asset hashes, ZIP CRC and bootstrap absence verified. No connected phone, no ARM/device/UI/TTS or phone latency claim.

Assistant semantic review:raw17/100 correct(including5 borderline),12 conservative; final74 outputs include15 correct(12 conservative). Old GRU14/100(including4 borderline),10 conservative. Gold-gloss raw35/100 correct. Improvement is limited; report explicitly records guard misses/false rejects and proxy metric limits. No tuning on these Test results.

Delivery:deliverables/android-pretrained-sentences-20261102/ with main APK, float backup, device-test APK, selected checkpoint, runtime model, training/noise/selection/freeze provenance, CSV and Chinese result report.
