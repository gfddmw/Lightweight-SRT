#include "srt/ctc_prefix_beam_decoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace srt {
namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kExpCutoff = -35.0;

struct BeamScore {
    double blank = kNegInf;
    double non_blank = kNegInf;

    double Total() const noexcept {
        return CtcPrefixBeamDecoder::LogAdd2(blank, non_blank);
    }
};

struct PrefixKey {
    std::vector<int> tokens;
    std::size_t hash = 0;

    int LastToken() const noexcept {
        return tokens.empty() ? -1 : tokens.back();
    }

    PrefixKey Extend(int token) const {
        PrefixKey ext;
        ext.tokens.reserve(tokens.size() + 1);
        ext.tokens.insert(ext.tokens.end(), tokens.begin(), tokens.end());
        ext.tokens.push_back(token);
        // Polynomial rolling hash consistent with Kotlin PrefixKey.
        ext.hash = hash * 31u + static_cast<std::size_t>(token);
        return ext;
    }

    bool operator==(const PrefixKey& other) const noexcept {
        return hash == other.hash && tokens == other.tokens;
    }
};

struct PrefixKeyHash {
    std::size_t operator()(const PrefixKey& key) const noexcept {
        return key.hash;
    }
};

struct ScoredBeam {
    PrefixKey prefix;
    BeamScore score;
    double total = kNegInf;
};

}  // namespace

CtcPrefixBeamDecoder::CtcPrefixBeamDecoder(CtcDecoderConfig config) : config_(config) {
    if (config_.blank_id < 0) {
        throw std::invalid_argument("blank_id must be non-negative");
    }
    if (config_.token_min_id < 0 || config_.token_max_id < config_.token_min_id) {
        throw std::invalid_argument("Invalid token id range");
    }
    if (!std::isfinite(config_.temperature) || config_.temperature <= 0.0f) {
        throw std::invalid_argument("temperature must be finite and positive");
    }
    if (!std::isfinite(config_.blank_bias) || !std::isfinite(config_.word_bonus)) {
        throw std::invalid_argument("blank_bias and word_bonus must be finite");
    }
    if (config_.beam_width <= 0 || config_.token_top_k <= 0 || config_.max_alternatives <= 0) {
        throw std::invalid_argument("beam_width, token_top_k, and max_alternatives must be positive");
    }
}

double CtcPrefixBeamDecoder::LogAdd2(double a, double b) noexcept {
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    const double hi = std::max(a, b);
    const double lo = std::min(a, b);
    const double diff = lo - hi;
    if (diff < kExpCutoff) return hi;
    return hi + std::log1p(std::exp(diff));
}

double CtcPrefixBeamDecoder::LogAdd3(double a, double b, double c) noexcept {
    return LogAdd2(LogAdd2(a, b), c);
}

CtcDecodeResult CtcPrefixBeamDecoder::Decode(const float* logits,
                                             int time_steps,
                                             int class_count) const {
    if (logits == nullptr) {
        throw std::invalid_argument("logits pointer must not be null");
    }
    if (time_steps <= 0) {
        throw std::invalid_argument("time_steps must be positive");
    }
    if (class_count <= config_.blank_id) {
        throw std::invalid_argument("blank_id is outside class_count");
    }

    const auto start_tp = std::chrono::steady_clock::now();

    const double inv_temp = 1.0 / static_cast<double>(config_.temperature);
    const int blank_id = config_.blank_id;
    const double blank_bias = static_cast<double>(config_.blank_bias);
    const int token_min = config_.token_min_id;
    const int token_max = std::min(config_.token_max_id, class_count - 1);
    const int top_k = config_.token_top_k;
    const int beam_width = config_.beam_width;

    // Reusable per-frame scratch arrays (zero per-frame heap allocation).
    std::vector<int> top_ids(static_cast<std::size_t>(top_k + 1), -1);
    std::vector<double> top_raw_scores(static_cast<std::size_t>(top_k + 1), kNegInf);

    std::vector<ScoredBeam> active_beams;
    active_beams.reserve(static_cast<std::size_t>(beam_width));
    active_beams.push_back(ScoredBeam{PrefixKey{}, BeamScore{0.0, kNegInf}, 0.0});

    std::unordered_map<PrefixKey, BeamScore, PrefixKeyHash> next_map;
    next_map.reserve(static_cast<std::size_t>(beam_width * 4));

    int blank_frames_skipped = 0;

    for (int t = 0; t < time_steps; ++t) {
        const float* frame = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(class_count);
        double maximum = kNegInf;
        int top_count = 0;

        // Pass 1: global max and unboxed top-K gloss candidates.
        for (int token = 0; token < class_count; ++token) {
            double scaled = static_cast<double>(frame[token]) * inv_temp;
            if (token == blank_id) scaled += blank_bias;
            if (scaled > maximum) maximum = scaled;

            if (token >= token_min && token <= token_max) {
                if (top_count < top_k || scaled > top_raw_scores[static_cast<std::size_t>(top_count - 1)]) {
                    int pos = (top_count < top_k) ? top_count : (top_count - 1);
                    while (pos > 0 && scaled > top_raw_scores[static_cast<std::size_t>(pos - 1)]) {
                        top_ids[static_cast<std::size_t>(pos)] = top_ids[static_cast<std::size_t>(pos - 1)];
                        top_raw_scores[static_cast<std::size_t>(pos)] = top_raw_scores[static_cast<std::size_t>(pos - 1)];
                        --pos;
                    }
                    top_ids[static_cast<std::size_t>(pos)] = token;
                    top_raw_scores[static_cast<std::size_t>(pos)] = scaled;
                    if (top_count < top_k) ++top_count;
                }
            }
        }

        // Pass 2: exact log-normalizer across all classes.
        double sum_exp = 0.0;
        for (int token = 0; token < class_count; ++token) {
            double scaled = static_cast<double>(frame[token]) * inv_temp;
            if (token == blank_id) scaled += blank_bias;
            const double diff = scaled - maximum;
            if (diff > kExpCutoff) {
                sum_exp += std::exp(diff);
            }
        }
        const double log_normalizer = maximum + std::log(sum_exp);
        const double blank_acoustic =
            (static_cast<double>(frame[blank_id]) * inv_temp + blank_bias) - log_normalizer;

        // High-confidence blank-frame fast path (matches Kotlin CtcPrefixBeamDecoder.kt).
        if (config_.enable_blank_skip && blank_acoustic >= config_.blank_skip_log_prob) {
            ++blank_frames_skipped;
            for (auto& beam : active_beams) {
                const double next_blank = beam.total + blank_acoustic;
                beam.score.blank = next_blank;
                beam.score.non_blank = kNegInf;
                beam.total = next_blank;
            }
            continue;
        }

        next_map.clear();
        for (const auto& beam : active_beams) {
            const PrefixKey& prefix = beam.prefix;
            const BeamScore& score = beam.score;

            auto& same_target = next_map[prefix];
            same_target.blank = LogAdd3(
                same_target.blank,
                score.blank + blank_acoustic,
                score.non_blank + blank_acoustic);

            const int end_token = prefix.LastToken();
            for (int k = 0; k < top_count; ++k) {
                const int token = top_ids[static_cast<std::size_t>(k)];
                if (token == blank_id) continue;
                const double acoustic = top_raw_scores[static_cast<std::size_t>(k)] - log_normalizer;
                if (acoustic < config_.token_prune_log_prob) break;

                if (token == end_token) {
                    same_target.non_blank = LogAdd2(
                        same_target.non_blank,
                        score.non_blank + acoustic);
                    if (score.blank > kNegInf) {
                        PrefixKey extended = prefix.Extend(token);
                        auto& ext_target = next_map[extended];
                        ext_target.non_blank = LogAdd2(
                            ext_target.non_blank,
                            score.blank + acoustic);
                    }
                } else {
                    PrefixKey extended = prefix.Extend(token);
                    auto& ext_target = next_map[extended];
                    ext_target.non_blank = LogAdd3(
                        ext_target.non_blank,
                        score.blank + acoustic,
                        score.non_blank + acoustic);
                }
            }
        }

        std::vector<ScoredBeam> next_list;
        next_list.reserve(next_map.size());
        for (auto& kv : next_map) {
            const double tot = kv.second.Total();
            next_list.push_back(ScoredBeam{kv.first, kv.second, tot});
        }
        if (static_cast<int>(next_list.size()) > beam_width) {
            std::partial_sort(
                next_list.begin(),
                next_list.begin() + beam_width,
                next_list.end(),
                [](const ScoredBeam& a, const ScoredBeam& b) { return a.total > b.total; });
            next_list.resize(static_cast<std::size_t>(beam_width));
        } else {
            std::sort(
                next_list.begin(),
                next_list.end(),
                [](const ScoredBeam& a, const ScoredBeam& b) { return a.total > b.total; });
        }
        active_beams = std::move(next_list);
    }

    const auto end_tp = std::chrono::steady_clock::now();
    const double decode_ms =
        std::chrono::duration<double, std::milli>(end_tp - start_tp).count();

    CtcDecodeResult result;
    result.stats.total_frames = time_steps;
    result.stats.blank_frames_skipped = blank_frames_skipped;
    result.stats.decode_ms = decode_ms;

    if (active_beams.empty()) {
        return result;
    }

    const double word_bonus = static_cast<double>(config_.word_bonus);
    if (word_bonus != 0.0) {
        std::sort(
            active_beams.begin(),
            active_beams.end(),
            [word_bonus](const ScoredBeam& a, const ScoredBeam& b) {
                const double ra = a.total + word_bonus * static_cast<double>(a.prefix.tokens.size());
                const double rb = b.total + word_bonus * static_cast<double>(b.prefix.tokens.size());
                return ra > rb;
            });
    }

    const int top_alt_count = std::min(config_.max_alternatives, static_cast<int>(active_beams.size()));
    const ScoredBeam& best = active_beams[0];
    const double norm = std::exp(best.total / static_cast<double>(time_steps));
    result.confidence = static_cast<float>(std::clamp(norm, 0.0, 1.0));

    const double max_rank_score =
        best.total + word_bonus * static_cast<double>(best.prefix.tokens.size());
    double weight_sum = 0.0;
    for (int i = 0; i < top_alt_count; ++i) {
        const auto& item = active_beams[static_cast<std::size_t>(i)];
        const double rank_score =
            item.total + word_bonus * static_cast<double>(item.prefix.tokens.size());
        weight_sum += std::exp(rank_score - max_rank_score);
    }

    result.alternatives.reserve(static_cast<std::size_t>(top_alt_count));
    for (int i = 0; i < top_alt_count; ++i) {
        const auto& item = active_beams[static_cast<std::size_t>(i)];
        const double rank_score =
            item.total + word_bonus * static_cast<double>(item.prefix.tokens.size());
        CtcDecodeAlternative alt;
        alt.token_ids = item.prefix.tokens;
        alt.log_score = item.total;
        alt.relative_weight = static_cast<float>(std::exp(rank_score - max_rank_score) / weight_sum);
        result.alternatives.push_back(std::move(alt));
    }
    result.token_ids = result.alternatives[0].token_ids;
    return result;
}

CtcDecodeResult CtcPrefixBeamDecoder::DecodeGreedy(const float* logits,
                                                   int time_steps,
                                                   int class_count) const {
    if (logits == nullptr) {
        throw std::invalid_argument("logits pointer must not be null");
    }
    if (time_steps <= 0 || class_count <= config_.blank_id) {
        throw std::invalid_argument("Invalid time_steps or class_count");
    }

    const auto start_tp = std::chrono::steady_clock::now();

    const float inv_temp = 1.0f / config_.temperature;
    const int blank_id = config_.blank_id;
    const float blank_bias = config_.blank_bias;
    const int token_min = config_.token_min_id;
    const int token_max = std::min(config_.token_max_id, class_count - 1);

    std::vector<int> collapsed;
    collapsed.reserve(static_cast<std::size_t>(std::min(time_steps, 16)));
    int prev_id = -1;

    for (int t = 0; t < time_steps; ++t) {
        const float* frame = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(class_count);
        int best_id = blank_id;
        float best_score = frame[blank_id] * inv_temp + blank_bias;
        for (int token = token_min; token <= token_max; ++token) {
            if (token == blank_id) continue;
            const float score = frame[token] * inv_temp;
            if (score > best_score) {
                best_score = score;
                best_id = token;
            }
        }
        if (best_id != blank_id && best_id != prev_id) {
            collapsed.push_back(best_id);
        }
        prev_id = best_id;
    }

    const auto end_tp = std::chrono::steady_clock::now();
    CtcDecodeResult result;
    result.token_ids = collapsed;
    result.confidence = collapsed.empty() ? 0.0f : 1.0f;
    result.alternatives.push_back(CtcDecodeAlternative{collapsed, 0.0, 1.0f});
    result.stats.total_frames = time_steps;
    result.stats.decode_ms =
        std::chrono::duration<double, std::milli>(end_tp - start_tp).count();
    return result;
}

}  // namespace srt
