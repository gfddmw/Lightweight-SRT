#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "srt/ctc_prefix_beam_decoder.hpp"
#include "srt/npy_loader.hpp"

namespace {

void AssertTrue(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("ASSERTION FAILED: " + msg);
    }
}

void TestLogAddStability() {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    AssertTrue(srt::CtcPrefixBeamDecoder::LogAdd2(neg_inf, -2.5) == -2.5, "LogAdd2(-inf, x)");
    AssertTrue(srt::CtcPrefixBeamDecoder::LogAdd2(-2.5, neg_inf) == -2.5, "LogAdd2(x, -inf)");
    const double sum = srt::CtcPrefixBeamDecoder::LogAdd2(0.0, 0.0);
    AssertTrue(std::abs(sum - std::log(2.0)) < 1e-12, "LogAdd2(0, 0) == ln(2)");
    const double sum3 = srt::CtcPrefixBeamDecoder::LogAdd3(0.0, 0.0, 0.0);
    AssertTrue(std::abs(sum3 - std::log(3.0)) < 1e-12, "LogAdd3(0, 0, 0) == ln(3)");
}

void TestRepeatedAndSeparatedTokens() {
    srt::CtcDecoderConfig cfg;
    cfg.blank_id = 10;
    cfg.token_min_id = 0;
    cfg.token_max_id = 9;
    cfg.temperature = 1.0f;
    cfg.blank_bias = 0.0f;
    cfg.beam_width = 8;
    cfg.token_top_k = 5;

    const int C = 11;
    // Frames: [5, 5, blank, 5, 7] -> should decode to [5, 5, 7]
    const int T = 5;
    std::vector<float> logits(static_cast<std::size_t>(T * C), -20.0f);
    logits[0 * C + 5] = 10.0f;
    logits[1 * C + 5] = 10.0f;
    logits[2 * C + 10] = 15.0f;
    logits[3 * C + 5] = 10.0f;
    logits[4 * C + 7] = 10.0f;

    srt::CtcPrefixBeamDecoder decoder(cfg);
    const auto beam_res = decoder.Decode(logits.data(), T, C);
    const auto greedy_res = decoder.DecodeGreedy(logits.data(), T, C);

    const std::vector<int> expected{5, 5, 7};
    AssertTrue(beam_res.token_ids == expected, "Beam search must collapse adjacent duplicates and keep blank-separated duplicates");
    AssertTrue(greedy_res.token_ids == expected, "Greedy CTC must match expected token sequence");
    AssertTrue(beam_res.stats.blank_frames_skipped == 1, "High-confidence blank frame at t=2 should trigger blank-skip fast path");
}

void TestBlankSkipParity() {
    srt::CtcDecoderConfig fast_cfg;
    fast_cfg.blank_id = 20;
    fast_cfg.token_min_id = 4;
    fast_cfg.token_max_id = 19;
    fast_cfg.temperature = 1.75f;
    fast_cfg.blank_bias = -0.4f;
    fast_cfg.beam_width = 16;
    fast_cfg.token_top_k = 12;
    fast_cfg.enable_blank_skip = true;

    srt::CtcDecoderConfig full_cfg = fast_cfg;
    full_cfg.enable_blank_skip = false;

    const int C = 21;
    const int T = 12;
    std::vector<float> logits(static_cast<std::size_t>(T * C), -15.0f);
    for (int t = 0; t < T; ++t) {
        if (t == 2) {
            logits[static_cast<std::size_t>(t * C + 6)] = 8.0f;
            logits[static_cast<std::size_t>(t * C + 7)] = 7.2f;
        } else if (t == 6) {
            logits[static_cast<std::size_t>(t * C + 11)] = 9.0f;
        } else if (t == 9) {
            logits[static_cast<std::size_t>(t * C + 15)] = 8.5f;
        } else {
            // Very high-confidence blank frames
            logits[static_cast<std::size_t>(t * C + 20)] = 25.0f;
        }
    }

    srt::CtcPrefixBeamDecoder fast_dec(fast_cfg);
    srt::CtcPrefixBeamDecoder full_dec(full_cfg);

    const auto fast_res = fast_dec.Decode(logits.data(), T, C);
    const auto full_res = full_dec.Decode(logits.data(), T, C);

    AssertTrue(fast_res.stats.blank_frames_skipped == 9, "Expected 9 blank frames skipped");
    AssertTrue(fast_res.token_ids == full_res.token_ids, "Blank-skip fast path must match exact top-1 tokens");
    AssertTrue(std::abs(fast_res.alternatives[0].log_score - full_res.alternatives[0].log_score) < 1e-4,
               "Blank-skip log score must closely match full expansion");
}

void TestNpyLoaderAndPack() {
    // Write a minimal valid NumPy v1.0 .npy file shaped (4, 77, 9) float32
    const std::string tmp_path = "test_skeleton_tmp.npy";
    {
        std::ofstream f(tmp_path, std::ios::binary);
        const std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (4, 77, 9), }";
        std::size_t total_prefix = 10 + dict.size() + 1;
        std::size_t pad = (16 - (total_prefix % 16)) % 16;
        std::string header = dict + std::string(pad, ' ') + "\n";
        const uint16_t hlen = static_cast<uint16_t>(header.size());

        f.write("\x93NUMPY", 6);
        const uint8_t ver[2] = {1, 0};
        f.write(reinterpret_cast<const char*>(ver), 2);
        f.write(reinterpret_cast<const char*>(&hlen), 2);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));

        std::vector<float> payload(4 * 77 * 9, 0.0f);
        for (int t = 0; t < 4; ++t) {
            for (int v = 0; v < 77; ++v) {
                for (int c = 0; c < 9; ++c) {
                    payload[static_cast<std::size_t>((t * 77 + v) * 9 + c)] =
                        static_cast<float>(c * 1000 + t * 100 + v);
                }
            }
        }
        f.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size() * sizeof(float)));
    }

    const auto arr = srt::LoadNpyFloat32(tmp_path);
    std::remove(tmp_path.c_str());

    AssertTrue(arr.shape.size() == 3 && arr.shape[0] == 4 && arr.shape[1] == 77 && arr.shape[2] == 9,
               "Parsed .npy shape mismatch");

    std::vector<float> packed;
    const int64_t frames = srt::PackSkeletonToNctvm(arr, packed);
    AssertTrue(frames == 4, "Packed frame count mismatch");
    AssertTrue(packed.size() == 3 * 4 * 77, "Packed buffer size mismatch");

    // Verify [c=2, t=3, v=42]
    const float expected = 2000.0f + 300.0f + 42.0f;
    const float actual = packed[static_cast<std::size_t>((2 * 4 + 3) * 77 + 42)];
    AssertTrue(actual == expected, "Packed [C, T, V] layout transpose mismatch");
}

}  // namespace

int main() {
    try {
        TestLogAddStability();
        TestRepeatedAndSeparatedTokens();
        TestBlankSkipParity();
        TestNpyLoaderAndPack();
        std::cout << "[PASS] All C++17 CTC decoder & NPY loader unit tests passed!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
