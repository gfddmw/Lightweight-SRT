# Qwen3-1.7B Offline Translation Baseline

**Goal:** Establish whether an unfine-tuned instruction model improves gloss-to-Chinese meaning on the same fixed Dev100, separately for gold and real-recognizer inputs.

**Scope:** Desktop only. Preserve Android/T5 assets, previous experiments, guard and historical Test100. No fine-tuning, paid APIs, changes to shared Python, or stopping unrelated jobs. Use official pinned Qwen3-1.7B GGUF Q8 weights and an isolated pinned llama.cpp runtime because existing GPU jobs leave about3.6GiB free. Clearly report quantization and desktop-only timing.

- [x] Pin model/runtime revisions, verify downloads against published hashes and retain manifests; inference binds only127.0.0.1.
- [x] Add failing tests for Dev-only selection, Train-only in-context examples, reference-free prompts, local-only endpoint, response validation and resume identity/prefix protection.
- [x] Implement the baseline runner and tests. Fixed8Train examples selected deterministically before Dev generation; disable thinking explicitly. Use a fixed bounded output length and sampling recipe. Count abstentions, invalid and truncated outputs in all-sample denominators.
- [x] Run smoke on invented/Train inputs to validate runtime/format/disabled reasoning, then freeze prompt, IDs, decoding, model and guard before actual Dev200 generation. No prompt tuning on Dev results.
- [x] Generate100gold-gloss and100recognized-gloss rows on the already fixed unique Dev100. Preserve raw replies, usage/timing, inputs and all identities. Apply existing guard separately without changing it.
- [x] Explicitly review sentence meanings for both settings, compare recognized-gloss results against actual T5 Lite on the same IDs, report correct/partial/incorrect/abstain and critical errors. Assistant judgment is not independent human gold or new Test accuracy.
- [x] Verify completion, relevant tests and artifact hashes; deliver a standalone report and reproducible scripts, not an Android package. Include an honest decision on whether LoRA/Android adaptation is justified.

## Completed evidence — 2026-11-02

Official QwenGGUF90862c4 Q8_0 SHA061b54da... verified; pinned llama.cppb11960CUDA12.4 published archives and56 extracted files verified. Loopback PID/path/model/port attribution matched and owned server stopped after inference.

200 fixed Dev rows completed,100gold+100recognized, allstop, no reasoning/truncation, eightTrain examples, no fine-tuning/Android/Test use. T5 standard-input control added with actualLite on same100IDs, no cross-dataset comparison.

Assistant review: goldT537(9borderline,28strict) vsQwen44(12borderline,32strict); recognizedT58(2borderline,6strict) vsQwen13(5borderline,8strict). Guarded strict counts equal28/28gold and6/6recognized. Conclusion:no clear real-recognition deployment breakthrough; defer Android adaptation.

Six baseline tests pass. Prompt and outputs frozen; after completion only resume setting/input checks and scoring-source identity were hardened, with original executed source snapshot retained at its frozen hash. CSV/data/reference checks independently verified. Delivery:deliverables/qwen3-1.7b-offline-baseline-20261102/.
