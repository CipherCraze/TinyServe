#pragma once
// Loader for the Hugging Face reference dumps written by scripts/dump_reference.py (plan Day 3).
// Each dump is <dir>/p<i>_<name>.bin (raw little-endian float32) + <dir>/p<i>_<name>.json.

#include <cstdint>
#include <string>
#include <vector>

struct RefTensor {
    std::vector<int64_t> shape;  // e.g. {T, 768}
    std::vector<float> data;     // row-major, numel() values
    std::vector<int32_t> ids;    // token ids of the prompt
    std::string prompt;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
};

// Loads <dir>/<stem>.bin and <dir>/<stem>.json, e.g. load_ref("ref/fp32", "p0_embed").
// Throws std::runtime_error if a file is missing or the sizes disagree.
RefTensor load_ref(const std::string& dir, const std::string& stem);

// Comparison metrics from plan §14.3.
struct CompareStats {
    double cosine = 0;   // cosine similarity of the two flattened tensors
    double max_abs = 0;  // max |a - b|
    double rel_max = 0;  // max |a - b| / max |b|
};
CompareStats compare(const float* got, const float* ref, size_t n);
