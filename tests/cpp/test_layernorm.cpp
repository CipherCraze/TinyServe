// Day 3: LayerNorm kernel vs a CPU reference, then vs Hugging Face's layer-0 ln_1.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_utils.h"
#include "tinyserve/kernels.h"
#include "tinyserve/ref_dump.h"
#include "tinyserve/weights.h"

using namespace testutil;

namespace {

// CPU reference in double precision.
std::vector<float> layernorm_cpu(const std::vector<float>& x, const std::vector<float>& g,
                                 const std::vector<float>& b, int rows, int C, float eps) {
    std::vector<float> out(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[(size_t)r * C];
        double mean = 0, var = 0;
        for (int c = 0; c < C; ++c) mean += xr[c];
        mean /= C;
        for (int c = 0; c < C; ++c) var += (xr[c] - mean) * (xr[c] - mean);
        var /= C;
        const double rstd = 1.0 / std::sqrt(var + eps);
        for (int c = 0; c < C; ++c)
            out[(size_t)r * C + c] = (float)((xr[c] - mean) * rstd * g[c] + b[c]);
    }
    return out;
}

// shift > 0 moves x and out by `shift` halves, so they are NOT 16-byte aligned: the launcher
// must then fall back to the generic kernel (Day 10) and still be correct.
void check_random(int rows, int C, float offset, int shift = 0) {
    std::mt19937 rng(42 + rows * 7 + C);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)rows * C), g(C), b(C);
    // A large offset tests numerical stability: a naive one-pass variance would lose precision.
    for (auto& v : x) v = offset + 3.f * nd(rng);
    for (auto& v : g) v = 1.f + 0.5f * nd(rng);
    for (auto& v : b) v = 0.1f * nd(rng);
    x = round_to_half(x);
    g = round_to_half(g);
    b = round_to_half(b);

    std::vector<float> x_buf(shift, 0.f);
    x_buf.insert(x_buf.end(), x.begin(), x.end());
    DeviceBuffer<half> d_x(to_half(x_buf)), d_g(to_half(g)), d_b(to_half(b)),
        d_out(std::vector<half>(x.size() + shift, __float2half(0.f)));  // zeroed padding
    launch_layernorm(d_x.get() + shift, d_g.get(), d_b.get(), d_out.get() + shift, rows, C, 1e-5f);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto all = to_float(d_out.download());
    std::vector<float> got(all.begin() + shift, all.end());
    auto ref = layernorm_cpu(x, g, b, rows, C, 1e-5f);
    for (size_t i = 0; i < ref.size(); ++i)
        // Output is rounded to FP16 (~5e-4 relative) plus small FP32 statistics error.
        ASSERT_NEAR(got[i], ref[i], 2e-3f * std::fabs(ref[i]) + 2e-3f)
            << "rows=" << rows << " C=" << C << " offset=" << offset << " i=" << i;
}

}  // namespace

TEST(LayerNorm, MatchesCpuReference) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int rows : {1, 7, 8, 9, 33, 512})
        // 256/512/768/1024 take the fast vectorized path, the others the generic one.
        for (int C : {32, 64, 256, 512, 768, 1000, 1024})  // 1000: not a multiple of 32
            check_random(rows, C, 0.f);
}

// Day 10: misaligned pointers must use the generic kernel, never a 16-byte load.
TEST(LayerNorm, MisalignedPointersFallBack) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int shift : {1, 2, 4}) check_random(9, 768, 0.f, shift);
}

TEST(LayerNorm, StableWithLargeMean) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    check_random(16, 768, 100.f);
}

TEST(LayerNorm, RejectsTooWide) {
    EXPECT_THROW(launch_layernorm(nullptr, nullptr, nullptr, nullptr, 1, 1025, 1e-5f),
                 std::invalid_argument);
}

// Chains our two Day 3 kernels: embedding -> layer 0's ln_1, compared with HF's ln_1 output.
TEST(LayerNorm, MatchesHuggingFaceLayer0) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const std::string ref = ref_dir("fp32");
    if (!exists(weights_path())) GTEST_SKIP() << "weights missing (scripts/download_weights.py)";
    if (!exists(ref + "/p0_ln1_0.bin")) GTEST_SKIP() << "ref missing (scripts/dump_reference.py)";

    GPT2Config cfg;
    GPT2Weights w = load_gpt2_weights(weights_path(), cfg);
    const int C = cfg.n_embd;
    for (int p = 0; p < 10; ++p) {
        const std::string stem = "p" + std::to_string(p) + "_ln1_0";
        if (!exists(ref + "/" + stem + ".bin")) continue;
        RefTensor r = load_ref(ref, stem);
        const int N = (int)r.ids.size();

        std::vector<int> pos(N);
        std::iota(pos.begin(), pos.end(), 0);
        DeviceBuffer<int> d_ids(std::vector<int>(r.ids.begin(), r.ids.end())), d_pos(pos);
        DeviceBuffer<half> d_x((size_t)N * C), d_ln((size_t)N * C);
        launch_embedding(d_ids.get(), d_pos.get(), w.wte, w.wpe, d_x.get(), N, C);
        launch_layernorm(d_x.get(), w.layers[0].ln1_g, w.layers[0].ln1_b, d_ln.get(), N, C,
                         cfg.ln_eps);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got = to_float(d_ln.download());
        CompareStats s = compare(got.data(), r.data.data(), got.size());
        printf("  p%d (T=%3d)  cosine=%.7f  rel_max=%.2e  max_abs=%.2e\n", p, N, s.cosine,
               s.rel_max, s.max_abs);
        // Per-layer tolerances from plan §14.3.
        EXPECT_GE(s.cosine, 0.999) << "prompt " << p;
        EXPECT_LE(s.rel_max, 1e-2) << "prompt " << p;
    }
    free_gpt2_weights(w);
}

// Day 4: fused residual + bias + LayerNorm. Checks BOTH outputs: the updated residual stream
// (x_inout) and the normalized values (ln_out).
TEST(LayerNorm, ResidualBiasMatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int rows : {1, 7, 9, 64})
        for (int C : {64, 256, 512, 768, 1000, 1024}) {
            std::mt19937 rng(rows * 131 + C);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> x((size_t)rows * C), d(x.size()), bias(C), g(C), b(C);
            for (auto& v : x) v = 4.f * nd(rng);
            for (auto& v : d) v = nd(rng);
            for (auto& v : bias) v = 0.2f * nd(rng);
            for (auto& v : g) v = 1.f + 0.5f * nd(rng);
            for (auto& v : b) v = 0.1f * nd(rng);
            for (auto* vec : {&x, &d, &bias, &g, &b}) *vec = round_to_half(*vec);

            // CPU reference, mirroring the kernel: the sum is computed in FP32, stored as FP16,
            // and the LayerNorm statistics use the (unrounded) FP32 sum.
            std::vector<float> sum(x.size());
            for (size_t i = 0; i < x.size(); ++i) sum[i] = x[i] + d[i] + bias[i % C];
            auto x_ref = round_to_half(sum);
            auto ln_ref = layernorm_cpu(sum, g, b, rows, C, 1e-5f);

            DeviceBuffer<half> dx(to_half(x)), dd(to_half(d)), dbias(to_half(bias)), dg(to_half(g)),
                db(to_half(b)), dln(x.size());
            launch_residual_bias_layernorm(dx.get(), dd.get(), dbias.get(), dg.get(), db.get(),
                                           dln.get(), rows, C, 1e-5f);
            CUDA_CHECK(cudaDeviceSynchronize());

            auto x_got = to_float(dx.download());
            auto ln_got = to_float(dln.download());
            for (size_t i = 0; i < x.size(); ++i) {
                ASSERT_EQ(x_got[i], x_ref[i])
                    << "residual rows=" << rows << " C=" << C << " i=" << i;
                ASSERT_NEAR(ln_got[i], ln_ref[i], 2e-3f * std::fabs(ln_ref[i]) + 2e-3f)
                    << "ln rows=" << rows << " C=" << C << " i=" << i;
            }
        }
}
