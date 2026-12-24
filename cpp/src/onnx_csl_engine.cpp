#include "srt/onnx_csl_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace srt {
namespace {

#ifdef _WIN32
std::wstring ToOrtPath(const std::string& utf8_path) {
    if (utf8_path.empty()) return {};
    const int needed = MultiByteToWideChar(
        CP_UTF8, 0, utf8_path.c_str(), static_cast<int>(utf8_path.size()), nullptr, 0);
    if (needed <= 0) {
        throw std::runtime_error("Failed to convert UTF-8 model path to wide string: " + utf8_path);
    }
    std::wstring wide(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(
        CP_UTF8, 0, utf8_path.c_str(), static_cast<int>(utf8_path.size()), &wide[0], needed);
    return wide;
}
#else
std::string ToOrtPath(const std::string& utf8_path) {
    return utf8_path;
}
#endif

Ort::SessionOptions BuildSessionOptions(const EngineOptions& opts, bool& xnnpack_active) {
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(std::max(1, opts.intra_op_threads));
    so.SetInterOpNumThreads(std::max(1, opts.inter_op_threads));
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (opts.enable_mem_pattern) {
        so.EnableMemPattern();
    } else {
        so.DisableMemPattern();
    }
    if (opts.enable_cpu_mem_arena) {
        so.EnableCpuMemArena();
    } else {
        so.DisableCpuMemArena();
    }

    xnnpack_active = false;
    if (opts.try_xnnpack) {
        try {
            std::unordered_map<std::string, std::string> ep_opts;
            ep_opts["intra_op_num_threads"] = std::to_string(std::max(1, opts.intra_op_threads));
            so.AppendExecutionProvider("XNNPACK", ep_opts);
            xnnpack_active = true;
        } catch (const Ort::Exception&) {
            // Standard desktop ORT CPU builds may not include XNNPACK EP; gracefully fall back to CPU EP.
            xnnpack_active = false;
        }
    }
    return so;
}

}  // namespace

OnnxCslEngine::OnnxCslEngine(const std::string& acoustic_model_path,
                             const std::string& gloss_lm_model_path,
                             EngineOptions options)
    : env_(ORT_LOGGING_LEVEL_WARNING, "lightweight_srt_cpp"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (acoustic_model_path.empty()) {
        throw std::invalid_argument("acoustic_model_path must not be empty");
    }

    Ort::SessionOptions acoustic_opts = BuildSessionOptions(options, xnnpack_enabled_);
    const auto acoustic_path = ToOrtPath(acoustic_model_path);
    acoustic_session_ = std::make_unique<Ort::Session>(env_, acoustic_path.c_str(), acoustic_opts);

    if (!gloss_lm_model_path.empty()) {
        bool lm_xnnpack = false;
        EngineOptions lm_cfg = options;
        lm_cfg.try_xnnpack = false;  // Tiny 3.49 MiB LM runs fastest directly on CPU EP.
        Ort::SessionOptions lm_opts = BuildSessionOptions(lm_cfg, lm_xnnpack);
        const auto lm_path = ToOrtPath(gloss_lm_model_path);
        gloss_lm_session_ = std::make_unique<Ort::Session>(env_, lm_path.c_str(), lm_opts);
        reusable_lm_ids_.reserve(static_cast<std::size_t>(kGlossLmMaxLen));
    }
}

double OnnxCslEngine::RunAcoustic(const float* joints_nctvm,
                                  int64_t num_frames,
                                  std::vector<float>& out_logits,
                                  int64_t& out_steps,
                                  int64_t& out_classes) {
    if (joints_nctvm == nullptr || num_frames <= 0) {
        throw std::invalid_argument("joints_nctvm must be non-null and num_frames > 0");
    }

    const std::array<int64_t, 5> input_shape{1, kChannels, num_frames, kJointsCount, 1};
    const std::size_t input_elems =
        static_cast<std::size_t>(kChannels * num_frames * kJointsCount);

    // Zero-copy wrapper over caller's contiguous float32 buffer.
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_,
        const_cast<float*>(joints_nctvm),
        input_elems,
        input_shape.data(),
        input_shape.size());

    static constexpr const char* kInputNames[] = {"joints"};
    static constexpr const char* kOutputNames[] = {"ctc_logits"};

    const auto t0 = std::chrono::steady_clock::now();
    auto outputs = acoustic_session_->Run(
        Ort::RunOptions{nullptr},
        kInputNames,
        &input_tensor,
        1,
        kOutputNames,
        1);
    const auto t1 = std::chrono::steady_clock::now();

    const auto type_info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = type_info.GetShape();
    if (shape.size() != 3 || shape[0] != 1) {
        throw std::runtime_error("Unexpected acoustic output shape; expected [1, T', C].");
    }

    out_steps = shape[1];
    out_classes = shape[2];
    const std::size_t out_elems = static_cast<std::size_t>(out_steps * out_classes);
    out_logits.resize(out_elems);

    const float* raw_out = outputs[0].GetTensorData<float>();
    std::memcpy(out_logits.data(), raw_out, out_elems * sizeof(float));

    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double OnnxCslEngine::ScoreGlossSequence(const std::vector<int>& token_ids, double* elapsed_ms) {
    if (!gloss_lm_session_) {
        throw std::runtime_error("GlossLM session was not loaded.");
    }

    // Input sequence: [BOS, t_0, t_1, ..., t_{n-1}], predicting [t_0, ..., t_{n-1}, EOS].
    reusable_lm_ids_.clear();
    reusable_lm_ids_.push_back(kGlossLmBosId);
    const std::size_t max_tokens = static_cast<std::size_t>(kGlossLmMaxLen - 1);
    const std::size_t used_tokens = std::min(token_ids.size(), max_tokens);
    for (std::size_t i = 0; i < used_tokens; ++i) {
        reusable_lm_ids_.push_back(static_cast<int64_t>(token_ids[i]));
    }

    const int64_t seq_len = static_cast<int64_t>(reusable_lm_ids_.size());
    const std::array<int64_t, 2> input_shape{1, seq_len};

    Ort::Value input_tensor = Ort::Value::CreateTensor<int64_t>(
        memory_info_,
        reusable_lm_ids_.data(),
        reusable_lm_ids_.size(),
        input_shape.data(),
        input_shape.size());

    static constexpr const char* kInputNames[] = {"input_ids"};
    static constexpr const char* kOutputNames[] = {"log_probs"};

    const auto t0 = std::chrono::steady_clock::now();
    auto outputs = gloss_lm_session_->Run(
        Ort::RunOptions{nullptr},
        kInputNames,
        &input_tensor,
        1,
        kOutputNames,
        1);
    const auto t1 = std::chrono::steady_clock::now();

    if (elapsed_ms != nullptr) {
        *elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    const auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[1] != seq_len) {
        throw std::runtime_error("Unexpected GlossLM output shape.");
    }
    const int64_t vocab_dim = shape[2];
    const float* log_probs = outputs[0].GetTensorData<float>();

    double total_lp = 0.0;
    for (std::size_t pos = 0; pos < used_tokens; ++pos) {
        const int64_t target = static_cast<int64_t>(token_ids[pos]);
        if (target >= 0 && target < vocab_dim) {
            total_lp += static_cast<double>(log_probs[static_cast<int64_t>(pos) * vocab_dim + target]);
        }
    }
    // Add EOS log-probability from final position.
    if (kGlossLmEosId < vocab_dim) {
        total_lp += static_cast<double>(
            log_probs[static_cast<int64_t>(used_tokens) * vocab_dim + kGlossLmEosId]);
    }
    return total_lp;
}

std::vector<RescoredHypothesis> OnnxCslEngine::RescoreHypotheses(
    const std::vector<CtcDecodeAlternative>& alternatives,
    double lm_weight,
    double* total_lm_ms) {
    std::vector<RescoredHypothesis> scored;
    scored.reserve(alternatives.size());
    double sum_ms = 0.0;

    for (const auto& alt : alternatives) {
        RescoredHypothesis h;
        h.token_ids = alt.token_ids;
        h.acoustic_log_score = alt.log_score;
        if (gloss_lm_session_) {
            double ms = 0.0;
            h.lm_log_score = ScoreGlossSequence(alt.token_ids, &ms);
            sum_ms += ms;
        }
        h.combined_score = h.acoustic_log_score + lm_weight * h.lm_log_score;
        scored.push_back(std::move(h));
    }

    std::sort(scored.begin(), scored.end(),
              [](const RescoredHypothesis& a, const RescoredHypothesis& b) {
                  return a.combined_score > b.combined_score;
              });

    if (total_lm_ms != nullptr) {
        *total_lm_ms = sum_ms;
    }
    return scored;
}

std::vector<std::string> OnnxCslEngine::LoadVocab(const std::string& vocab_path) {
    std::ifstream file(vocab_path);
    if (!file) {
        throw std::runtime_error("Failed to open vocab file: " + vocab_path);
    }
    std::vector<std::string> vocab;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        vocab.push_back(std::move(line));
    }
    return vocab;
}

std::string OnnxCslEngine::FormatGlosses(const std::vector<int>& token_ids,
                                         const std::vector<std::string>& vocab) {
    std::string out;
    for (std::size_t i = 0; i < token_ids.size(); ++i) {
        if (i > 0) out += ' ';
        const int id = token_ids[i];
        if (id >= 0 && static_cast<std::size_t>(id) < vocab.size()) {
            out += vocab[static_cast<std::size_t>(id)];
        } else {
            out += "#" + std::to_string(id);
        }
    }
    return out;
}

LatencyStats OnnxCslEngine::SummarizeLatencies(std::vector<double> samples_ms) {
    LatencyStats s;
    if (samples_ms.empty()) return s;

    std::sort(samples_ms.begin(), samples_ms.end());
    s.runs = static_cast<int>(samples_ms.size());
    s.min_ms = samples_ms.front();
    s.max_ms = samples_ms.back();
    s.mean_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) /
                static_cast<double>(samples_ms.size());

    auto percentile = [&](double p) -> double {
        const double idx = p * static_cast<double>(samples_ms.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
        const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
        const double frac = idx - static_cast<double>(lo);
        return samples_ms[lo] * (1.0 - frac) + samples_ms[hi] * frac;
    };

    s.p50_ms = percentile(0.50);
    s.p90_ms = percentile(0.90);
    s.p99_ms = percentile(0.99);
    return s;
}

}  // namespace srt
