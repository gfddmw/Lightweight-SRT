#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace srt {

struct NpyArrayF32 {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

/**
 * Minimal zero-dependency NumPy `.npy` (v1.0 / v2.0, little-endian float32, C-order) loader.
 * Used to load real CSL-Daily 77-point skeleton sequences directly in C++ without Python.
 */
inline NpyArrayF32 LoadNpyFloat32(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open .npy file: " + path);
    }

    char magic[6]{};
    file.read(magic, 6);
    if (!file || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid .npy magic header in: " + path);
    }

    uint8_t major = 0;
    uint8_t minor = 0;
    file.read(reinterpret_cast<char*>(&major), 1);
    file.read(reinterpret_cast<char*>(&minor), 1);

    uint32_t header_len = 0;
    if (major == 1) {
        uint16_t len16 = 0;
        file.read(reinterpret_cast<char*>(&len16), 2);
        header_len = len16;
    } else if (major == 2 || major == 3) {
        file.read(reinterpret_cast<char*>(&header_len), 4);
    } else {
        throw std::runtime_error("Unsupported .npy format version in: " + path);
    }

    std::string header(header_len, '\0');
    file.read(&header[0], static_cast<std::streamsize>(header_len));
    if (!file) {
        throw std::runtime_error("Truncated .npy header in: " + path);
    }

    if (header.find("'<f4'") == std::string::npos &&
        header.find("\"<f4\"") == std::string::npos &&
        header.find("'f4'") == std::string::npos) {
        throw std::runtime_error("Only little-endian float32 (<f4) .npy files are supported: " + header);
    }
    if (header.find("'fortran_order': True") != std::string::npos) {
        throw std::runtime_error("Fortran-order .npy arrays are not supported.");
    }

    const std::size_t shape_key = header.find("'shape'");
    if (shape_key == std::string::npos) {
        throw std::runtime_error("Missing 'shape' in .npy header.");
    }
    const std::size_t lparen = header.find('(', shape_key);
    const std::size_t rparen = header.find(')', lparen);
    if (lparen == std::string::npos || rparen == std::string::npos) {
        throw std::runtime_error("Malformed 'shape' tuple in .npy header.");
    }

    NpyArrayF32 arr;
    std::string tuple_str = header.substr(lparen + 1, rparen - lparen - 1);
    std::size_t pos = 0;
    while (pos < tuple_str.size()) {
        while (pos < tuple_str.size() && (tuple_str[pos] == ' ' || tuple_str[pos] == ',')) {
            ++pos;
        }
        if (pos >= tuple_str.size()) break;
        std::size_t end = pos;
        while (end < tuple_str.size() && tuple_str[end] >= '0' && tuple_str[end] <= '9') {
            ++end;
        }
        if (end == pos) {
            throw std::runtime_error("Unexpected character in .npy shape tuple: " + tuple_str);
        }
        arr.shape.push_back(std::stoll(tuple_str.substr(pos, end - pos)));
        pos = end;
    }

    int64_t total_elems = 1;
    for (int64_t d : arr.shape) {
        if (d <= 0) {
            throw std::runtime_error("Non-positive dimension in .npy shape.");
        }
        total_elems *= d;
    }

    arr.data.resize(static_cast<std::size_t>(total_elems));
    file.read(reinterpret_cast<char*>(arr.data.data()),
              static_cast<std::streamsize>(arr.data.size() * sizeof(float)));
    if (!file) {
        throw std::runtime_error("Truncated float32 payload in: " + path);
    }
    return arr;
}

/**
 * Converts a skeleton tensor shaped [T, 77, C>=3] or [C>=3, T, 77] into the
 * contiguous ONNX acoustic input layout [1, 3, T, 77, 1], reusing `out_buffer`.
 * Returns the frame count `T`.
 */
inline int64_t PackSkeletonToNctvm(const NpyArrayF32& raw, std::vector<float>& out_buffer) {
    constexpr int64_t kJoints = 77;
    constexpr int64_t kChannels = 3;

    if (raw.shape.size() != 3) {
        throw std::runtime_error("Expected 3D skeleton .npy array ([T,77,C] or [C,T,77]).");
    }

    int64_t num_frames = 0;
    if (raw.shape[1] == kJoints && raw.shape[2] >= kChannels) {
        // Layout: [T, 77, C] -> transpose to [3, T, 77]
        num_frames = raw.shape[0];
        const int64_t src_c = raw.shape[2];
        out_buffer.resize(static_cast<std::size_t>(kChannels * num_frames * kJoints));
        for (int64_t c = 0; c < kChannels; ++c) {
            float* dst_c = out_buffer.data() + c * num_frames * kJoints;
            for (int64_t t = 0; t < num_frames; ++t) {
                const float* src_t = raw.data.data() + (t * kJoints * src_c);
                float* dst_t = dst_c + t * kJoints;
                for (int64_t v = 0; v < kJoints; ++v) {
                    dst_t[v] = src_t[v * src_c + c];
                }
            }
        }
        return num_frames;
    }

    if (raw.shape[0] >= kChannels && raw.shape[2] == kJoints) {
        // Layout: [C, T, 77] -> slice first 3 channels directly
        num_frames = raw.shape[1];
        const std::size_t elems = static_cast<std::size_t>(kChannels * num_frames * kJoints);
        out_buffer.resize(elems);
        std::memcpy(out_buffer.data(), raw.data.data(), elems * sizeof(float));
        return num_frames;
    }

    throw std::runtime_error("Unsupported skeleton shape; expected [T, 77, >=3] or [>=3, T, 77].");
}

}  // namespace srt
