# Local sentence evaluation

**Goal:** Measure the configured Android pipeline's whole-sentence Chinese output on every CSL-Daily Test example using the local PC and the user-authorized Qwen key.

**Scope:** There is no connected Android device. Use the APK's actual PTL, matching PyTorch 1.13.1 runtime, vocabulary, CTC calibration and live application prompt; inputs are the existing desktop holistic77 features, with each Test clip treated as an independent utterance. Exclude camera extraction and automatic segmentation from any accuracy/latency claim. Do not send references to Qwen or reuse unrelated test sentences as dialogue context.

**Plan:**

- [x] Validate normalization, failure-inclusive exact accuracy, character metrics, request isolation and Android response validation with focused tests.
- [ ] Run the exact packaged model on all 1176 Test features; record model/input identities and fresh predictions. Full evaluation deferred; partial recognition cache retained, not a complete Test claim.
- [x] Send three initial predictions to the configured Qwen endpoint and verify real successful responses. After observed generation latency of approximately 18 seconds/request, ask whether to do a 100-sample quick run or all 1176. Continue the first 100 while awaiting a reply, then complete the quick run on the stated assumption; no user confirmation of the full run was received. Save every dispatched/completed request and do not silently retry paid requests.
- [x] Report normalized whole-sentence exact match, character error rate, character BLEU-4 and ROUGE-L, gloss WER, failures, token usage and host timing for the fixed first 100 Test samples. Show representative examples and explicit limits.

API credentials are read only from the explicitly user-configured private APK and never written to reports, command-line arguments or source files. Evaluation records contain public dataset text and predictions, not credentials.

## Completed quick-run evidence

`output/sentence-evaluation-20261031-v3/评估报告.md`: 100/100 processed, 92 successful generations, 8 network failures/timeouts, 4 normalized exact matches; successful-response generation mean 18.66 seconds. This is not semantic accuracy, a full-Test result, or phone-camera evidence. A read-only code review found no reference leakage/material decoder mismatch and prompted durable per-response checkpoints plus retention of token usage for rejected model output. The exact adapter snapshot and artifact identities are retained with the results.
