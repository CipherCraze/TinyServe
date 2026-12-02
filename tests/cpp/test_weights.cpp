// Day 2 checkpoint: load the real GPT-2 weights, verify the parameter count and that
// 5 sampled values survived the F32 -> FP16 conversion on the GPU.
// Skipped automatically if there is no GPU or the weights haven't been downloaded
// (run: python scripts/download_weights.py).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/safetensors.h"
#include "tinyserve/weights.h"

namespace {

std::string weights_path() {
    if (const char* p = std::getenv("TINYSERVE_WEIGHTS")) return p;
    return std::string(TINYSERVE_SOURCE_DIR) + "/weights/gpt2/model.safetensors";
}

bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

// Reads one FP32 value straight from the file (the "ground truth").
float file_value(const SafetensorsFile& f, const std::string& name, size_t index) {
    std::string key = f.contains(name) ? name : "transformer." + name;
    const auto& e = f.at(key);
    std::vector<float> all(static_cast<size_t>(e.numel()));
    f.read_raw(e, all.data());
    return all.at(index);
}

// Reads one FP16 value back from the GPU.
float device_value(const half* p, size_t index) {
    half h;
    CUDA_CHECK(cudaMemcpy(&h, p + index, sizeof(half), cudaMemcpyDeviceToHost));
    return __half2float(h);
}

}  // namespace

TEST(Weights, LoadsGPT2AndMatchesFile) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const std::string path = weights_path();
    if (!std::filesystem::exists(path))
        GTEST_SKIP() << "weights not found at " << path << " (run scripts/download_weights.py)";

    GPT2Config cfg;
    GPT2Weights w = load_gpt2_weights(path, cfg);
    EXPECT_EQ(static_cast<int64_t>(w.total_params), GPT2Config::kExpectedParams);
    printf("Loaded %zu parameters into %.1f MB of FP16 device memory\n", w.total_params,
           w.device_bytes / 1e6);

    SafetensorsFile f(path);
    struct Sample {
        const char* name;
        const half* ptr;
        size_t index;
    };
    const int C = cfg.n_embd;
    std::vector<Sample> samples = {
        {"wte.weight", w.wte, 0},                                                   // wte[0][0]
        {"wte.weight", w.wte, (size_t)cfg.eos_token * C + 767},                     // EOS row
        {"wpe.weight", w.wpe, (size_t)1023 * C + 5},                                // last position
        {"h.5.attn.c_attn.weight", w.layers[5].w_qkv, (size_t)100 * 3 * C + 2000},  // a V column
        {"h.11.mlp.c_proj.bias", w.layers[11].b_mlp_proj, 767},
    };
    for (const auto& s : samples) {
        float ref = file_value(f, s.name, s.index);
        float got = device_value(s.ptr, s.index);
        // FP16 keeps ~3 decimal digits: relative error <= 2^-11 for normal numbers.
        float tol = 1e-3f * std::fabs(ref) + 1e-6f;
        EXPECT_NEAR(got, ref, tol) << s.name << "[" << s.index << "]";
        printf("  %-24s [%8zu]  file=% .6f  gpu(fp16)=% .6f\n", s.name, s.index, ref, got);
    }
    free_gpt2_weights(w);
    EXPECT_EQ(w.device_buffer, nullptr);
}
