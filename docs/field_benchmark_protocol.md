# Smartphone Field & Wall-Clock Endpoint Benchmark Protocol

To close the gap between studio benchmarks (CSL-Daily solid background, whole-clip aligned) and everyday mobile signing, use this protocol when collecting and evaluating real-world smartphone clips.

## 1. Recommended Field Capture Matrix (24–40 Clips)

Collect short clips (1–3 continuous utterances per clip, 1080p/720p portrait `3:4` or `9:16`, 30 FPS) spanning 5 orthogonal dimensions:

| Dimension | Buckets | Purpose |
| :--- | :--- | :--- |
| `lighting` | `indoor_bright`, `indoor_dim`, `backlit_window`, `outdoor_sunlight` | MediaPipe hand/pose recall under exposure stress |
| `background` | `plain_wall`, `cluttered_room`, `street_motion` | False-hand rejection & torso lock stability |
| `camera_motion` | `tripod`, `handheld` | Tests `LiveSkeletonCanonicalizer` & hand velocity threshold |
| `distance` | `close`, `standard`, `far` | Tests shoulder-width scaling & `LiveFramingAdvisor` warnings |
| `signer` | `signer_01`, `signer_02`, ... | Cross-signer robustness |

## 2. Manifest Format (`field_manifest.json`)

```json
{
  "schema_version": 1,
  "samples": [
    {
      "sample_id": "field_001",
      "video": "clips/field_001.mp4",
      "reference_gloss": "今天 天气 很 好",
      "reference_sentence": "今天天气很好。",
      "expected_segments": 1,
      "lighting": "indoor_dim",
      "background": "cluttered_room",
      "camera_motion": "handheld",
      "distance": "standard",
      "signer": "signer_01"
    }
  ]
}
```

## 3. Wall-Clock Endpoint Evaluation (`RealtimeReplayEvaluationSession`)

On Android, `RealtimeReplayEvaluationSession` mirrors `MainActivity`'s live pipeline:
- Depth-1 replaceable pending-frame queue (`max_queue_depth <= 1`) with full lifecycle accounting (`camera_or_decoder_frames`, `gate_accepted`, `task_submitted`, `task_callbacks`, `task_busy_drops`, `queue_replacements`, `retained_frame_age_ms`).
- Upright isotropic projection (`LiveSkeletonCanonicalizer.toUprightIsotropic`) + 12-point bimanual velocity (`0.28 / s`).
- Unified endpointing (`80 ms` speculative, `180 ms` hands-dropped, `280 ms` hold-still) and valley-aware soft-cap splitting (`164..180` frames with `10`-frame tail overlap).

## 4. Aggregating Results & Checking Regression Gates

```bash
python scripts/evaluation/field_benchmark.py \
  --manifest data/field_benchmark/field_manifest.json \
  --results output/field_eval/results.jsonl \
  --evaluation-semantics realtime_replay \
  --strict-lifecycle \
  --max-wer 0.38 \
  --max-failure-rate 0.05 \
  --max-p95-rtf 0.35 \
  --output-json output/field_eval/summary.json \
  --output-md output/field_eval/summary.md
```
