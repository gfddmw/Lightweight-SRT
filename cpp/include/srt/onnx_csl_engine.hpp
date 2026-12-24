#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "srt/ctc_prefix_beam_decoder.hpp"

namespace srt {

struct EngineOptions {
    int intra_op_threads = 4;
    int inter_op_threads = 1;
    bool try_xnnpack = false;
    bool enable_mem_pattern = true;
    bool enable_cpu_mem_arena = true;
};

struct LatencyStats {
    int runs = 0;
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double p50_ms = 0.0;
    double p90_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
};

struct RescoredHypothesis {
    std::vector<int> token_ids;
    double acoustic_log_score = 0.0;
    double lm_log_score = 0.0;
    double combined_score = 0.0;
};

/**
 * RAII ONNX Runtime C++17 inference engine for Lightweight-SRT.
 *
 * Features:
 *  - Supports the graph-optimized INT8 QDQ ST-GCN + Conformer3 acoustic model
 *    (`joints: [1, 3, T, 77, 1]` -> `ctc_logits: [1, T', 2005]`).
 *  - Supports optional INT8 causal Transformer GlossLM (`gloss_lm_int8.onnx`)
 *    for N-best hypothesis rescoring (`bos_id=2005`, `eos_id=2006`).
 *  - Reuses contiguous staging buffers across invocations to minimize heap churn.
 */
class OnnxCslEngine {
public:
    OnnxCslEngine(const std::string& acoustic_model_path,
                  const std::string& gloss_lm_model_path = "",
                  EngineOptions options = {});

    OnnxCslEngine(const OnnxCslEngine&) = delete;
    OnnxCslEngine& operator=(const OnnxCslEngine&) = delete;

    // Runs acoustic inference on contiguous [1, 3, num_frames, 77, 1] float32 input.
    double RunAcoustic(const float* joints_nctvm,
                       int64_t num_frames,
                       std::vector<float>& out_logits,
                       int64_t& out_steps,
                       int64_t& out_classes);

    // Scores a single gloss token sequence with gloss_lm_int8.onnx (sum of causal log-probs).
    double ScoreGlossSequence(const std::vector<int>& token_ids, double* elapsed_ms = nullptr);

    // Rescores N-best CTC hypotheses using acoustic log_score + lm_weight * lm_log_score.
    std::vector<RescoredHypothesis> RescoreHypotheses(
        const std::vector<CtcDecodeAlternative>& alternatives,
        double lm_weight,
        double* total_lm_ms = nullptr);

    bool has_gloss_lm() const noexcept { return gloss_lm_session_ != nullptr; }
    bool xnnpack_enabled() const noexcept { return xnnpack_enabled_; }

    static std::vector<std::string> LoadVocab(const std::string& vocab_path);
    static std::string FormatGlosses(const std::vector<int>& token_ids,
                                     const std::vector<std::string>& vocab);
    static LatencyStats SummarizeLatencies(std::vector<double> samples_ms);

private:
    static constexpr int64_t kJointsCount = 77;
    static constexpr int64_t kChannels = 3;
    static constexpr int64_t kGlossLmBosId = 2005;
    static constexpr int64_t kGlossLmEosId = 2006;
    static constexpr int64_t kGlossLmMaxLen = 128;

    Ort::Env env_;
    Ort::MemoryInfo memory_info_;
    std::unique_ptr<Ort::Session> acoustic_session_;
    std::unique_ptr<Ort::Session> gloss_lm_session_;
    bool xnnpack_enabled_ = false;

    // Reusable buffers to avoid repeated per-call heap allocations.
    std::vector<int64_t> reusable_lm_ids_;
};

}  // namespace srt
