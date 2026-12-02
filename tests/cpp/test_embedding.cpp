// Day 3: embedding kernel vs a CPU reference, then vs Hugging Face's wte + wpe.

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

// CPU reference: out[t, c] = wte[ids[t], c] + wpe[pos[t], c], computed in FP32.
std::vector<float> embedding_cpu(const std::vector<int>& ids, const std::vector<int>& pos,
                                 const std::vector<float>& wte, const std::vector<float>& wpe,
                                 int C) {
    std::vector<float> out(ids.size() * C);
    for (size_t t = 0; t < ids.size(); ++t)
        for (int c = 0; c < C; ++c)
            out[t * C + c] = wte[(size_t)ids[t] * C + c] + wpe[(size_t)pos[t] * C + c];
    return out;
}

void check_random(int V, int T_max, int C, int N) {
    std::mt19937 rng(1234 + C + N);
    std::normal_distribution<float> dist(0.f, 0.1f);
    std::vector<float> wte(V * C), wpe(T_max * C);
    for (auto& x : wte) x = dist(rng);
    for (auto& x : wpe) x = dist(rng);
    wte = round_to_half(wte);  // the GPU tables are FP16, so the CPU sees the same values
    wpe = round_to_half(wpe);
    std::vector<int> ids(N), pos(N);
    for (int t = 0; t < N; ++t) {
        ids[t] = std::uniform_int_distribution<int>(0, V - 1)(rng);
        pos[t] = t % T_max;
    }

    DeviceBuffer<half> d_wte(to_half(wte)), d_wpe(to_half(wpe)), d_out((size_t)N * C);
    DeviceBuffer<int> d_ids(ids), d_pos(pos);
    launch_embedding(d_ids.get(), d_pos.get(), d_wte.get(), d_wpe.get(), d_out.get(), N, C);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto got = to_float(d_out.download());
    auto ref = embedding_cpu(ids, pos, wte, wpe, C);
    for (size_t i = 0; i < ref.size(); ++i)
        // The only error is rounding the sum to FP16: at most half an FP16 ulp (~2^-11 relative).
        ASSERT_NEAR(got[i], ref[i], 1e-3f * std::fabs(ref[i]) + 1e-7f)
            << "C=" << C << " N=" << N << " i=" << i;
}

}  // namespace

TEST(Embedding, MatchesCpuReference) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    check_random(/*V=*/50, /*T_max=*/16, /*C=*/8, /*N=*/1);
    check_random(50, 16, 8, 13);
    check_random(1000, 1024, 768, 37);  // GPT-2's width
    check_random(1000, 1024, 768, 512);
}

TEST(Embedding, RejectsOddWidth) {
    EXPECT_THROW(launch_embedding(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 7),
                 std::invalid_argument);
}

// The plan's Day 3 checkpoint: cosine >= 0.9999 vs HF's wte + wpe on prompt 0.
// Also checked on the other 9 prompts.
TEST(Embedding, MatchesHuggingFace) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const std::string ref = ref_dir("fp32");
    if (!exists(weights_path())) GTEST_SKIP() << "weights missing (scripts/download_weights.py)";
    if (!exists(ref + "/p0_embed.bin")) GTEST_SKIP() << "ref missing (scripts/dump_reference.py)";

    GPT2Config cfg;
    GPT2Weights w = load_gpt2_weights(weights_path(), cfg);
    for (int p = 0; p < 10; ++p) {
        const std::string stem = "p" + std::to_string(p) + "_embed";
        if (!exists(ref + "/" + stem + ".bin")) continue;
        RefTensor r = load_ref(ref, stem);
        const int N = (int)r.ids.size();
        ASSERT_EQ(r.shape, (std::vector<int64_t>{N, cfg.n_embd}));

        std::vector<int> pos(N);
        std::iota(pos.begin(), pos.end(), 0);  // positions 0, 1, ..., N-1
        DeviceBuffer<int> d_ids(std::vector<int>(r.ids.begin(), r.ids.end())), d_pos(pos);
        DeviceBuffer<half> d_out((size_t)N * cfg.n_embd);
        launch_embedding(d_ids.get(), d_pos.get(), w.wte, w.wpe, d_out.get(), N, cfg.n_embd);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got = to_float(d_out.download());
        CompareStats s = compare(got.data(), r.data.data(), got.size());
        printf("  p%d (T=%3d)  cosine=%.7f  rel_max=%.2e  max_abs=%.2e\n", p, N, s.cosine,
               s.rel_max, s.max_abs);
        EXPECT_GE(s.cosine, 0.9999) << "prompt " << p;
        EXPECT_LE(s.rel_max, 1e-2) << "prompt " << p;
    }
    free_gpt2_weights(w);
}
