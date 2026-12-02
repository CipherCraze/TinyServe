// Day 5: split_qkv and naive causal attention vs CPU references, then a full GPT-2 layer 0
// built from all kernels so far, compared with Hugging Face's block_0 output.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "test_utils.h"
#include "tinyserve/gemm.h"
#include "tinyserve/kernels.h"
#include "tinyserve/ref_dump.h"
#include "tinyserve/weights.h"

using namespace testutil;

namespace {

std::vector<float> random_half_vec(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return round_to_half(v);
}

// CPU causal attention in double. q (already scaled), k, v, out: [T, H, D].
std::vector<double> attention_cpu(const std::vector<float>& q, const std::vector<float>& k,
                                  const std::vector<float>& v, int T, int H, int D) {
    std::vector<double> out((size_t)T * H * D, 0.0);
    std::vector<double> p(T);
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < T; ++i) {
            double m = -INFINITY;
            for (int j = 0; j <= i; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d)
                    s += (double)q[((size_t)i * H + h) * D + d] * k[((size_t)j * H + h) * D + d];
                p[j] = s;
                m = std::fmax(m, s);
            }
            double sum = 0;
            for (int j = 0; j <= i; ++j) sum += (p[j] = std::exp(p[j] - m));
            for (int j = 0; j <= i; ++j)
                for (int d = 0; d < D; ++d)
                    out[((size_t)i * H + h) * D + d] += p[j] / sum * v[((size_t)j * H + h) * D + d];
        }
    return out;
}

void check_attention(int T, int H, int D) {
    std::mt19937 rng(T * 101 + H * 7 + D);
    const size_t n = (size_t)T * H * D;
    // Scores of a few units, like real attention after the 1/sqrt(D) scaling.
    auto q = random_half_vec(n, 1.f / std::sqrt((float)D) * 2.f, rng);
    auto k = random_half_vec(n, 1.f, rng);
    auto v = random_half_vec(n, 1.f, rng);

    DeviceBuffer<half> dq(to_half(q)), dk(to_half(k)), dv(to_half(v)), dout(n);
    DeviceBuffer<float> scores((size_t)H * T * T);
    launch_attention_naive(dq.get(), dk.get(), dv.get(), dout.get(), scores.get(), T, H, D);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto got = to_float(dout.download());
    auto ref = attention_cpu(q, k, v, T, H, D);
    for (size_t i = 0; i < n; ++i)
        ASSERT_NEAR(got[i], ref[i], 2e-3 * std::fabs(ref[i]) + 2e-3)
            << "T=" << T << " H=" << H << " D=" << D << " token " << i / (H * D) << " head "
            << (i / D) % H << " dim " << i % D;
}

}  // namespace

TEST(SplitQKV, MatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const int N = 5, H = 3, D = 4, C = H * D;
    const float scale = 0.5f;
    std::mt19937 rng(7);
    auto qkv = random_half_vec((size_t)N * 3 * C, 1.f, rng);
    auto b = random_half_vec(3 * C, 1.f, rng);
    DeviceBuffer<half> dqkv(to_half(qkv)), db(to_half(b)), dq(N * C), dk(N * C), dv(N * C);
    launch_split_qkv(dqkv.get(), db.get(), dq.get(), dk.get(), dv.get(), N, H, D, scale);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto q = to_float(dq.download()), k = to_float(dk.download()), v = to_float(dv.download());
    for (int t = 0; t < N; ++t)
        for (int c = 0; c < C; ++c) {
            const float* row = &qkv[(size_t)t * 3 * C];
            const size_t i = (size_t)t * C + c;
            EXPECT_NEAR(q[i], (row[c] + b[c]) * scale, 2e-3) << "q t=" << t << " c=" << c;
            EXPECT_NEAR(k[i], row[C + c] + b[C + c], 2e-3) << "k t=" << t << " c=" << c;
            EXPECT_NEAR(v[i], row[2 * C + c] + b[2 * C + c], 2e-3) << "v t=" << t << " c=" << c;
        }
}

// The plan's Day 5 checkpoint: T in {1, 5, 64}, with GPT-2's 12 heads x 64 dims.
TEST(AttentionNaive, MatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int T : {1, 5, 64}) check_attention(T, 12, 64);
}

TEST(AttentionNaive, MatchesCpuEdgeSizes) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int T : {2, 31, 32, 33, 100}) check_attention(T, 12, 64);
    check_attention(7, 2, 8);  // tiny heads: catches any hard-coded 12 or 64
}

// The first token can only attend to itself, so its output must equal its own v exactly.
TEST(AttentionNaive, FirstTokenSeesOnlyItself) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const int T = 4, H = 2, D = 8;
    std::mt19937 rng(3);
    const size_t n = (size_t)T * H * D;
    auto q = random_half_vec(n, 1.f, rng), k = random_half_vec(n, 1.f, rng),
         v = random_half_vec(n, 1.f, rng);
    DeviceBuffer<half> dq(to_half(q)), dk(to_half(k)), dv(to_half(v)), dout(n);
    DeviceBuffer<float> scores((size_t)H * T * T);
    launch_attention_naive(dq.get(), dk.get(), dv.get(), dout.get(), scores.get(), T, H, D);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = to_float(dout.download());
    for (int i = 0; i < H * D; ++i) EXPECT_FLOAT_EQ(got[i], v[i]) << i;
}

// Bonus check (ahead of Day 6): one complete transformer block built from every kernel so far,
//   x = embed;  x += attn(LN1(x)) @ W_proj + b;  x += GELU(LN2(x) @ W_fc + b) @ W_mproj + b
// compared with HF's block_0 output on all 10 prompts, using the plan's §14.3 tolerances.
TEST(Layer0, MatchesHuggingFaceBlock0) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const std::string ref32 = ref_dir("fp32"), ref16 = ref_dir("fp16");
    if (!exists(weights_path())) GTEST_SKIP() << "weights missing (scripts/download_weights.py)";
    if (!exists(ref32 + "/p0_block_0.bin")) GTEST_SKIP() << "ref missing (dump_reference.py)";

    GPT2Config cfg;
    const int C = cfg.n_embd, H = cfg.n_head, D = cfg.head_dim, F = cfg.mlp_hidden;
    GPT2Weights w = load_gpt2_weights(weights_path(), cfg);
    const LayerWeights& L = w.layers[0];
    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));

    for (int p = 0; p < 10; ++p) {
        const std::string stem = "p" + std::to_string(p) + "_block_0";
        if (!exists(ref32 + "/" + stem + ".bin")) continue;
        RefTensor r = load_ref(ref32, stem);
        const int N = (int)r.ids.size();

        std::vector<int> pos(N);
        std::iota(pos.begin(), pos.end(), 0);
        DeviceBuffer<int> d_ids(std::vector<int>(r.ids.begin(), r.ids.end())), d_pos(pos);
        DeviceBuffer<half> x((size_t)N * C), ln((size_t)N * C), qkv((size_t)N * 3 * C),
            q((size_t)N * C), k((size_t)N * C), v((size_t)N * C), att((size_t)N * C),
            proj((size_t)N * C), fc((size_t)N * F);
        DeviceBuffer<float> scores((size_t)H * N * N);

        launch_embedding(d_ids.get(), d_pos.get(), w.wte, w.wpe, x.get(), N, C);
        launch_layernorm(x.get(), L.ln1_g, L.ln1_b, ln.get(), N, C, cfg.ln_eps);
        gemm_xw(cublas, ln.get(), L.w_qkv, qkv.get(), N, C, 3 * C);
        launch_split_qkv(qkv.get(), L.b_qkv, q.get(), k.get(), v.get(), N, H, D,
                         1.f / std::sqrt((float)D));
        launch_attention_naive(q.get(), k.get(), v.get(), att.get(), scores.get(), N, H, D);
        gemm_xw(cublas, att.get(), L.w_attn_proj, proj.get(), N, C, C);
        launch_residual_bias_layernorm(x.get(), proj.get(), L.b_attn_proj, L.ln2_g, L.ln2_b,
                                       ln.get(), N, C, cfg.ln_eps);
        gemm_xw(cublas, ln.get(), L.w_fc, fc.get(), N, C, F);
        launch_bias_gelu(fc.get(), L.b_fc, N, F);
        gemm_xw(cublas, fc.get(), L.w_mlp_proj, proj.get(), N, F, C);
        // Second residual. The fused kernel also normalizes with the NEXT layer's ln_1,
        // exactly as the real forward pass will (plan §8.2); here we only check x.
        launch_residual_bias_layernorm(x.get(), proj.get(), L.b_mlp_proj, w.layers[1].ln1_g,
                                       w.layers[1].ln1_b, ln.get(), N, C, cfg.ln_eps);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got = to_float(x.download());
        CompareStats s = compare(got.data(), r.data.data(), got.size());
        // Yardstick (plan §14.3 criterion 3): how far is PyTorch's own FP16 run from FP32?
        RefTensor r16 = load_ref(ref16, stem);
        CompareStats s16 = compare(r16.data.data(), r.data.data(), r16.data.size());
        printf(
            "  p%d (T=%3d)  ours: cosine=%.7f rel_max=%.2e | HF-fp16: cosine=%.7f rel_max=%.2e\n",
            p, N, s.cosine, s.rel_max, s16.cosine, s16.rel_max);
        EXPECT_GE(s.cosine, 0.999) << "prompt " << p;
        EXPECT_LE(s.rel_max, 1e-2) << "prompt " << p;
    }
    cublasDestroy(cublas);
    free_gpt2_weights(w);
}
