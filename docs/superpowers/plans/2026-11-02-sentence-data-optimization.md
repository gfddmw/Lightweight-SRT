# Sentence Data Optimization Implementation Plan

**Goal:** Diagnose the current T5 learning chain, add auditable Train-only paired augmentation, train real candidates, select on Dev and deliver verified Android assets if quality improves.

**Architecture:** Keep the previous frozen guard, Test100, checkpoints and APKs unchanged. Compare the existing marker source with plain WordPiece input in a bounded memorization experiment before choosing a format. Augment aligned Train pairs through conservative synchronized slot changes with parent provenance; the phone remains the existing small cached T5.

**Tech Stack:** Existing local Transformers/PyTorch CUDA trainer, Python unittest, Lite1.13 exporter and Kotlin codec/JVM tests. Continue the dirty feature branch; no unrelated changes or commits, paid API calls, shared dependency changes or stopping other processes.

### Task 1 — Learning diagnostic
- [x] Add failing format tests: plain source omits unused markers, retains full primary and rejects unsupported formats.
- [x] Implement backward-compatible source format parameter and test it.
- [x] Add diagnostic runner: deterministic 64 unique Train pairs, both formats initialized from the same old checkpoint, bounded CUDA memory, teacher-forced target/start/EOS audit and actual autoregressive Train/Dev evaluation. Never evaluate Test.
- [x] Run both experiments to completion and save before/after metrics and token checks. Use Dev, not memorization, to decide full-run format.

### Task 2 — Auditable paired augmentation
- [x] Add tests for synchronized pronoun/day/number changes, conservative negation contrasts, rejection of ambiguous or misaligned seeds, deterministic deduplication and parent/split/tamper validation.
- [x] Implement src/common/sentence_pair_augmentation.py and a CLI builder. Derive every row from a unique Train parent; preserve provenance and skip unsupported constructions. Do not silently relabel generated rows as real recognition noise.
- [x] Build the actual dataset, audit counts and sample generated changes manually.

### Task 3 — Train and Dev comparison
- [x] Extend trainer with source format, bounded augmentation sampling and content-bound run identity. Add integrity tests proving resume detects changed settings/data. Retain actual Train-noise cache, with explicit in-sample noise limitation.
- [x] Train a format-only control and a matched augmented candidate from the same parent checkpoint and seed. Use fixed Dev populations; compare failure-inclusive and raw quality, critical facts, coverage and BGE proxies. Add a fixed Dev sentence sample for explicit assistant semantic review.
- [x] Select only if the candidate improves Dev evidence; otherwise preserve production and report negative results. Do not modify guard from observed Test examples or start costly out-of-fold ASR training as part of this bounded stage.

### Task 4 — Runtime and delivery
- [x] Carry selected source format through selection/export/vocabulary and Android codec, with Python/Kotlin parity fixtures and tests. Old manifests default to the old format.
- [x] Export actual Lite candidates, compare on the same Dev IDs to the old deployed model, verify native tokens/assets/signature, and build APK when justified.
- [x] Deliver a separate dated report and artifacts with exact diagnostic, augmentation, training and Dev results. State remaining out-of-fold noise, candidate reranking and human-review work explicitly; retain the previous Test100 as historical evidence, with no rerun for tuning.

Validation: Python relevant unittest suites; Gradle :app:testHolisticCanaryDebugUnitTest and :app:assembleHolisticCanaryDebug :app:assembleHolisticCanaryDebugAndroidTest; APK ZIP/signature/asset hashes; no device claim without an actual connected phone.

## Completion evidence — 2026-11-02

Diagnostic complete:both formats81.25%Train64 exact after300steps; decoder shift/EOS checked; original source retained because plain brought no Dev improvement. Final Train augmentation8282/2616parents:person8228,number15,negation35,time4; invalid intermediate artifacts never trained. No exact Train/Dev or augmentation/Dev pair overlap.

Control andaugmented actual6-epoch runs complete, each13190rows/epoch275updates, total1650. Source snapshots pinned. Raw-metric bestcontinuation was insufficient; augmented per-epoch snapshots retained and finalpostguard Dev choseepoch2. GPU proxy previous42.140,control40.927,augmented42.222. ActualLite512Dev selectedINT8beam4;model620139e613fdf4192684e27a4e8163a22002b154ef5228f356a41e2d16617681.

Fixed unique Dev100 anonymous assistant review:old/newrawcorrect8/8(including2borderlineeach),partial20/25;acceptedcorrect7/8,conservative5/6,coverage76/77. Tiny output-level gain only,no rawcorrect improvement,no significant/genericaccuracyclaim. Supplementaryfloatreview gives7acceptedcorrect; mainquantizedcandidatepassesnonregressiongate. OldTest100 neverrerunforselection; oldguard/model/APK/freeze preserved.

82Python and174JVM checks pass. Main,floatbackup,device-testAPK builds/signatures/ZIPCRC/assets verified. No phone/device/ARM/UI/TTS/camera timing claim. Delivery:deliverables/android-sentence-data-optimization-20261102/. OOFASR/general semanticreranking/independenthumanreview/newblindtest remain future stages, explicitly outside this bounded implementation.
