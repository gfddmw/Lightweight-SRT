#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace srt {

struct CtcDecoderConfig {
    int blank_id = 2004;
    int token_min_id = 4;
    int token_max_id = 2003;
    float temperature = 1.75f;
    float blank_bias = -0.4f;
    int beam_width = 16;
    int token_top_k = 12;
    int max_alternatives = 8;
    float word_bonus = 0.0f;
    bool enable_blank_skip = true;
    // Matches Kotlin CtcPrefixBeamDecoder.kt: ln(0.995) ~= -0.0050125418
    double blank_skip_log_prob = -0.005012541823544286;
    double token_prune_log_prob = -12.0;
};

struct CtcDecodeAlternative {
    std::vector<int> token_ids;
    double log_score = -std::numeric_limits<double>::infinity();
    float relative_weight = 0.0f;
};

struct CtcDecodeStats {
    int total_frames = 0;
    int blank_frames_skipped = 0;
    double decode_ms = 0.0;
};

struct CtcDecodeResult {
    std::vector<int> token_ids;
    float confidence = 0.0f;
    std::vector<CtcDecodeAlternative> alternatives;
    CtcDecodeStats stats;
};

/**
 * Pure C++17 low-allocation CTC Prefix Beam Search decoder.
 *
 * Numerically aligned with Android Kotlin `CtcPrefixBeamDecoder.kt`:
 *  - Calibrated temperature + blank bias log-softmax without allocating a full
 *    [class_count] probability array per frame.
 *  - High-confidence blank-frame fast path (P(blank) >= 0.995): updates active
 *    beams in-place without prefix-map expansion or sorting.
 *  - Tail token pruning (log_prob < -12.0) to eliminate negligible expansions.
 */
class CtcPrefixBeamDecoder {
public:
    explicit CtcPrefixBeamDecoder(CtcDecoderConfig config = {});

    CtcDecodeResult Decode(const float* logits, int time_steps, int class_count) const;
    CtcDecodeResult DecodeGreedy(const float* logits, int time_steps, int class_count) const;

    const CtcDecoderConfig& config() const noexcept { return config_; }

    static double LogAdd2(double a, double b) noexcept;
    static double LogAdd3(double a, double b, double c) noexcept;

private:
    CtcDecoderConfig config_;
};

}  // namespace srt
