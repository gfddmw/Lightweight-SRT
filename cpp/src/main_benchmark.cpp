#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "srt/ctc_prefix_beam_decoder.hpp"
#include "srt/npy_loader.hpp"
#include "srt/onnx_csl_engine.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

struct CliArgs {
    std::string acoustic_path;
    std::string gloss_lm_path;
    std::string vocab_path;
    std::string npy_path;
    int frames = 96;
    int threads = 4;
    int warmup = 5;
    int runs = 30;
    double lm_weight = 0.025;
    bool try_xnnpack = false;
    bool compare_blank_skip = true;
};

void PrintUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " --acoustic <model.onnx> [options]\n"
        << "Options:\n"
        << "  --acoustic <path>     Path to INT8/FP16 acoustic ONNX model (required)\n"
        << "  --gloss-lm <path>     Path to gloss_lm_int8.onnx (optional)\n"
        << "  --vocab <path>        Path to csl_daily_gloss_vocab.txt (optional)\n"
        << "  --npy <path>          Real CSL-Daily 77-pt skeleton .npy file (optional)\n"
        << "  --frames <T>          Synthetic sequence length if --npy omitted (default: 96)\n"
        << "  --threads <N>         ORT intra-op threads (default: 4)\n"
        << "  --warmup <N>          Warmup iterations (default: 5)\n"
        << "  --runs <N>            Measured benchmark iterations (default: 30)\n"
        << "  --lm-weight <W>       GlossLM rescoring weight (default: 0.025, matching CslDailyModelContract.kt)\n"
        << "  --xnnpack             Attempt to enable XNNPACK Execution Provider\n"
        << "  --no-compare-skip     Skip blank-skip ON vs OFF decoder comparison\n";
}

bool ParseArgs(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto next_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + name);
            }
            return argv[++i];
        };
        if (flag == "--acoustic") {
            args.acoustic_path = next_val(flag);
        } else if (flag == "--gloss-lm") {
            args.gloss_lm_path = next_val(flag);
        } else if (flag == "--vocab") {
            args.vocab_path = next_val(flag);
        } else if (flag == "--npy") {
            args.npy_path = next_val(flag);
        } else if (flag == "--frames") {
            args.frames = std::stoi(next_val(flag));
        } else if (flag == "--threads") {
            args.threads = std::stoi(next_val(flag));
        } else if (flag == "--warmup") {
            args.warmup = std::stoi(next_val(flag));
        } else if (flag == "--runs") {
            args.runs = std::stoi(next_val(flag));
        } else if (flag == "--lm-weight") {
            args.lm_weight = std::stod(next_val(flag));
        } else if (flag == "--xnnpack") {
            args.try_xnnpack = true;
        } else if (flag == "--no-compare-skip") {
            args.compare_blank_skip = false;
        } else if (flag == "-h" || flag == "--help") {
            PrintUsage(argv[0]);
            return false;
        } else {
            throw std::invalid_argument("Unknown argument: " + flag);
        }
    }
    if (args.acoustic_path.empty()) {
        PrintUsage(argv[0]);
        return false;
    }
    return true;
}

void PrintLatencyRow(const std::string& label, const srt::LatencyStats& s) {
    std::cout << std::fixed << std::setprecision(2)
              << "  " << std::left << std::setw(26) << label
              << " mean=" << std::setw(7) << s.mean_ms << " ms"
              << " | p50=" << std::setw(7) << s.p50_ms << " ms"
              << " | p90=" << std::setw(7) << s.p90_ms << " ms"
              << " | p99=" << std::setw(7) << s.p99_ms << " ms"
              << " | min=" << std::setw(7) << s.min_ms << " ms\n";
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        CliArgs args;
        if (!ParseArgs(argc, argv, args)) {
            return 0;
        }

        // 1. Prepare input skeleton buffer [1, 3, T, 77, 1].
        std::vector<float> joints_buf;
        int64_t num_frames = args.frames;
        if (!args.npy_path.empty()) {
            const auto raw = srt::LoadNpyFloat32(args.npy_path);
            num_frames = srt::PackSkeletonToNctvm(raw, joints_buf);
            std::cout << "[Input] Loaded real skeleton .npy: " << args.npy_path
                      << " -> [1, 3, " << num_frames << ", 77, 1]\n";
        } else {
            joints_buf.resize(static_cast<std::size_t>(3 * num_frames * 77));
            for (std::size_t i = 0; i < joints_buf.size(); ++i) {
                joints_buf[i] = 0.5f + 0.1f * std::sin(static_cast<float>(i) * 0.013f);
            }
            std::cout << "[Input] Synthetic skeleton tensor: [1, 3, " << num_frames << ", 77, 1]\n";
        }

        std::vector<std::string> vocab;
        if (!args.vocab_path.empty()) {
            vocab = srt::OnnxCslEngine::LoadVocab(args.vocab_path);
        }

        // 2. Initialize RAII ONNX Runtime C++17 engine.
        srt::EngineOptions opts;
        opts.intra_op_threads = args.threads;
        opts.try_xnnpack = args.try_xnnpack;

        srt::OnnxCslEngine engine(args.acoustic_path, args.gloss_lm_path, opts);
        std::cout << "[Engine] intra_op_threads=" << args.threads
                  << ", xnnpack_active=" << (engine.xnnpack_enabled() ? "true" : "false")
                  << ", gloss_lm=" << (engine.has_gloss_lm() ? "loaded" : "none") << "\n";

        std::vector<float> logits;
        int64_t out_steps = 0;
        int64_t out_classes = 0;

        // 3. Warmup.
        for (int i = 0; i < args.warmup; ++i) {
            engine.RunAcoustic(joints_buf.data(), num_frames, logits, out_steps, out_classes);
        }

        // 4. Measure acoustic inference.
        std::vector<double> acoustic_ms;
        acoustic_ms.reserve(static_cast<std::size_t>(args.runs));
        for (int i = 0; i < args.runs; ++i) {
            acoustic_ms.push_back(
                engine.RunAcoustic(joints_buf.data(), num_frames, logits, out_steps, out_classes));
        }

        std::cout << "[Acoustic] Output logits shape: [1, " << out_steps << ", " << out_classes << "]\n";

        // 5. Decode & benchmark CTC Prefix Beam Search (with and without blank-skip).
        srt::CtcDecoderConfig fast_cfg;
        fast_cfg.enable_blank_skip = true;
        srt::CtcPrefixBeamDecoder fast_decoder(fast_cfg);

        std::vector<double> beam_fast_ms;
        beam_fast_ms.reserve(static_cast<std::size_t>(args.runs));
        srt::CtcDecodeResult fast_res;
        for (int i = 0; i < args.runs; ++i) {
            fast_res = fast_decoder.Decode(
                logits.data(), static_cast<int>(out_steps), static_cast<int>(out_classes));
            beam_fast_ms.push_back(fast_res.stats.decode_ms);
        }

        const auto greedy_res = fast_decoder.DecodeGreedy(
            logits.data(), static_cast<int>(out_steps), static_cast<int>(out_classes));

        std::vector<double> beam_full_ms;
        srt::CtcDecodeResult full_res;
        if (args.compare_blank_skip) {
            srt::CtcDecoderConfig full_cfg = fast_cfg;
            full_cfg.enable_blank_skip = false;
            srt::CtcPrefixBeamDecoder full_decoder(full_cfg);
            beam_full_ms.reserve(static_cast<std::size_t>(args.runs));
            for (int i = 0; i < args.runs; ++i) {
                full_res = full_decoder.Decode(
                    logits.data(), static_cast<int>(out_steps), static_cast<int>(out_classes));
                beam_full_ms.push_back(full_res.stats.decode_ms);
            }
        }

        // 6. Optional GlossLM rescoring benchmark.
        std::vector<double> lm_ms;
        std::vector<srt::RescoredHypothesis> rescored;
        if (engine.has_gloss_lm() && !fast_res.alternatives.empty()) {
            for (int i = 0; i < args.warmup; ++i) {
                engine.RescoreHypotheses(fast_res.alternatives, args.lm_weight);
            }
            lm_ms.reserve(static_cast<std::size_t>(args.runs));
            for (int i = 0; i < args.runs; ++i) {
                double ms = 0.0;
                rescored = engine.RescoreHypotheses(fast_res.alternatives, args.lm_weight, &ms);
                lm_ms.push_back(ms);
            }
        }

        // 7. Print Latency Summary & Decoded Predictions.
        std::cout << "\n=== Latency Summary (" << args.runs << " runs, T=" << num_frames << ") ===\n";
        PrintLatencyRow("Acoustic ONNX Forward", srt::OnnxCslEngine::SummarizeLatencies(acoustic_ms));
        PrintLatencyRow("CTC Beam (Blank-Skip ON)", srt::OnnxCslEngine::SummarizeLatencies(beam_fast_ms));
        if (!beam_full_ms.empty()) {
            PrintLatencyRow("CTC Beam (Blank-Skip OFF)", srt::OnnxCslEngine::SummarizeLatencies(beam_full_ms));
        }
        if (!lm_ms.empty()) {
            PrintLatencyRow("GlossLM N-best Rescore", srt::OnnxCslEngine::SummarizeLatencies(lm_ms));
        }

        std::cout << "\n=== Decode Output ===\n";
        std::cout << "  Blank frames skipped : " << fast_res.stats.blank_frames_skipped
                  << " / " << fast_res.stats.total_frames << "\n";
        if (args.compare_blank_skip) {
            std::cout << "  Blank-skip parity    : "
                      << (fast_res.token_ids == full_res.token_ids ? "EXACT MATCH" : "DIFF") << "\n";
        }
        auto print_seq = [&](const std::string& tag, const std::vector<int>& ids) {
            std::cout << "  " << std::left << std::setw(20) << tag << " : [";
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << ids[i];
            }
            std::cout << "]";
            if (!vocab.empty()) {
                std::cout << " -> " << srt::OnnxCslEngine::FormatGlosses(ids, vocab);
            }
            std::cout << "\n";
        };

        print_seq("Greedy CTC", greedy_res.token_ids);
        print_seq("Beam CTC (Top-1)", fast_res.token_ids);
        if (!rescored.empty()) {
            print_seq("GlossLM Rescored", rescored[0].token_ids);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[Error] " << ex.what() << "\n";
        return 1;
    }
}
