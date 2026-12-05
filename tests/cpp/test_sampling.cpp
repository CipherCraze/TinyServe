// Day 11: CPU sampling (plan §11), GPU argmax (§9.9) and the last-token gather (§8.2).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "test_utils.h"
#include "tinyserve/kernels.h"
#include "tinyserve/sampler.h"

using namespace testutil;

namespace {

SamplingParams params(float temperature, int top_k = 0, float top_p = 1.f, uint64_t seed = 0) {
    SamplingParams p;
    p.temperature = temperature;
    p.top_k = top_k;
    p.top_p = top_p;
    p.seed = seed;
    return p;
}

// Draws n tokens and returns how often each id came up.
std::vector<double> frequencies(const std::vector<float>& logits, const SamplingParams& p, int n) {
    Sampler s(p);
    std::vector<long> count(logits.size(), 0);  // whole counts, so 1.0 means exactly "always"
    for (int i = 0; i < n; ++i) ++count[s.sample(logits.data(), (int)logits.size())];
    std::vector<double> f(logits.size());
    for (size_t i = 0; i < f.size(); ++i) f[i] = (double)count[i] / n;
    return f;
}

std::vector<double> softmax(const std::vector<float>& l, double t) {
    double m = -INFINITY, z = 0;
    for (float x : l) m = std::fmax(m, x);
    std::vector<double> p(l.size());
    for (size_t i = 0; i < l.size(); ++i) z += (p[i] = std::exp((l[i] - m) / t));
    for (double& x : p) x /= z;
    return p;
}

std::vector<float> random_logits(int V, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> l(V);
    for (auto& x : l) x = nd(rng);
    return l;
}

}  // namespace

// ---- Sampler (CPU only; runs in CI) -------------------------------------------------------------

TEST(Sampler, SameSeedSameTokens) {
    const auto logits = random_logits(50257, 1);
    for (const auto& p : {params(1.f, 0, 1.f, 42), params(0.8f, 50, 1.f, 42),
                          params(1.f, 0, 0.9f, 42), params(0.7f, 40, 0.95f, 42)}) {
        Sampler a(p), b(p);
        for (int i = 0; i < 50; ++i)
            ASSERT_EQ(a.sample(logits.data(), 50257), b.sample(logits.data(), 50257)) << i;
    }
}

TEST(Sampler, DifferentSeedsDiffer) {
    const auto logits = random_logits(50257, 2);
    Sampler a(params(1.f, 0, 1.f, 1)), b(params(1.f, 0, 1.f, 2));
    int same = 0;
    for (int i = 0; i < 50; ++i)
        same += a.sample(logits.data(), 50257) == b.sample(logits.data(), 50257);
    EXPECT_LT(same, 10);
}

// Pins the exact output for one seed, so a change that silently alters the random stream
// (breaking reproducibility of earlier runs, or across compilers in CI) is noticed.
TEST(Sampler, FixedSeedGivesKnownTokens) {
    const std::vector<float> logits = {1.f, 2.f, 3.f, 0.5f, 2.5f};
    Sampler s(params(1.f, 0, 1.f, 7));
    std::vector<int32_t> got;
    for (int i = 0; i < 8; ++i) got.push_back(s.sample(logits.data(), 5));
    // Recorded on Day 11 with MSVC. The RNG and the sampling arithmetic are fully specified, so
    // GCC on Linux (CI) must produce the same tokens.
    EXPECT_EQ(got, (std::vector<int32_t>{4, 4, 1, 4, 1, 0, 4, 4}));
}

TEST(Sampler, GreedyAndTopK1AreArgmax) {
    const auto logits = random_logits(1000, 3);
    const int32_t best = argmax_cpu(logits.data(), 1000);
    Sampler greedy(params(0.f, 0, 1.f, 5)), top1(params(1.5f, 1, 1.f, 5));
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(greedy.sample(logits.data(), 1000), best);
        EXPECT_EQ(top1.sample(logits.data(), 1000), best);
    }
}

TEST(Sampler, ArgmaxTieGoesToLowestIndex) {
    const std::vector<float> logits = {1.f, 5.f, 2.f, 5.f, 5.f};
    EXPECT_EQ(argmax_cpu(logits.data(), 5), 1);
}

TEST(Sampler, FrequenciesFollowTemperatureSoftmax) {
    const std::vector<float> logits = {1.f, 2.f, 0.f, 3.f, 1.5f};
    for (float t : {1.f, 0.5f, 2.f}) {
        const auto f = frequencies(logits, params(t, 0, 1.f, 11), 200000);
        const auto p = softmax(logits, t);
        for (size_t i = 0; i < p.size(); ++i)  // ~5 standard deviations
            EXPECT_NEAR(f[i], p[i], 5 * std::sqrt(p[i] * (1 - p[i]) / 200000) + 1e-4)
                << "T=" << t << " token " << i;
    }
}

TEST(Sampler, TopKOnlyPicksTheKBest) {
    const std::vector<float> logits = {0.1f, 3.f, 2.f, 0.f, 2.5f, -1.f};
    const auto f = frequencies(logits, params(1.f, 3, 1.f, 13), 100000);
    // Top 3 are ids 1, 4, 2; renormalized softmax over just those.
    const auto p = softmax({3.f, 2.5f, 2.f}, 1.0);
    EXPECT_NEAR(f[1], p[0], 0.01);
    EXPECT_NEAR(f[4], p[1], 0.01);
    EXPECT_NEAR(f[2], p[2], 0.01);
    EXPECT_EQ(f[0] + f[3] + f[5], 0.0);
}

TEST(Sampler, TopPKeepsTheSmallestNucleus) {
    // Probabilities 0.5, 0.3, 0.15, 0.05 (ids 2, 0, 3, 1).
    const std::vector<float> logits = {std::log(0.3f), std::log(0.05f), std::log(0.5f),
                                       std::log(0.15f)};
    // top_p = 0.7: 0.5 is not enough, 0.5 + 0.3 = 0.8 is -> ids {2, 0}, renormalized.
    auto f = frequencies(logits, params(1.f, 0, 0.7f, 17), 100000);
    EXPECT_NEAR(f[2], 0.5 / 0.8, 0.01);
    EXPECT_NEAR(f[0], 0.3 / 0.8, 0.01);
    EXPECT_EQ(f[1] + f[3], 0.0);
    // A tiny top_p keeps only the single most likely token.
    f = frequencies(logits, params(1.f, 0, 0.01f, 17), 1000);
    EXPECT_EQ(f[2], 1.0);
}

// top-p after top-k, as in Hugging Face: the nucleus is computed on the top-k renormalized probs.
TEST(Sampler, TopKThenTopP) {
    const std::vector<float> logits = {std::log(0.4f), std::log(0.3f), std::log(0.2f),
                                       std::log(0.1f)};
    // top_k = 2 -> {0: 0.4/0.7 = 0.571, 1: 0.429}; top_p = 0.5 -> only id 0 is needed.
    const auto f = frequencies(logits, params(1.f, 2, 0.5f, 19), 1000);
    EXPECT_EQ(f[0], 1.0);
}

// The fast top-p path (sorting only the best 64, then 256, ...) must give exactly the same tokens
// as top-p over fully sorted candidates; top_k = V forces nothing, so compare against a
// brute-force implementation over the real vocab size with a flat distribution (nucleus >> 64).
TEST(Sampler, FastTopPMatchesBruteForce) {
    const int V = 50257;
    std::vector<float> logits(V);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 0.3f);  // flat: the 0.9 nucleus is thousands wide
    for (auto& x : logits) x = nd(rng);
    const float top_p = 0.9f;
    std::vector<int32_t> order(V);
    for (int i = 0; i < V; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    // Same arithmetic as the sampler: float weights exp(logit - max), sums in double.
    const float m = logits[order[0]];
    auto w = [&](int i) {
        const float x = (logits[i] - m) * 1.f;
        return x < -80.f ? 0.f : std::exp(x);
    };
    double total = 0;
    for (int i = 0; i < V; ++i) total += w(i);
    int n = 0;
    double cum = 0;
    while (cum < top_p * total) cum += w(order[n++]);
    EXPECT_GT(n, 1000);  // really exercises several growth rounds

    Sampler s(params(1.f, 0, top_p, 29));
    std::mt19937_64 ref_rng(29);
    for (int draw = 0; draw < 20; ++draw) {
        const double u = static_cast<double>(ref_rng() >> 11) * (1.0 / 9007199254740992.0) * cum;
        double acc = 0;
        int32_t want = order[n - 1];
        for (int i = 0; i < n; ++i)
            if (u < (acc += w(order[i]))) {
                want = order[i];
                break;
            }
        ASSERT_EQ(s.sample(logits.data(), V), want) << "draw " << draw;
    }
}

TEST(Sampler, RejectsBadParams) {
    EXPECT_THROW(Sampler(params(-1.f)), std::invalid_argument);
    EXPECT_THROW(Sampler(params(std::nanf(""))), std::invalid_argument);
    EXPECT_THROW(Sampler(params(1.f, -1)), std::invalid_argument);
    EXPECT_THROW(Sampler(params(1.f, 0, 0.f)), std::invalid_argument);
    EXPECT_THROW(Sampler(params(1.f, 0, 1.5f)), std::invalid_argument);
}

// ---- GPU argmax
// -----------------------------------------------------------------------------------

TEST(Argmax, MatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int V : {1, 3, 31, 513, 50257}) {
        const int B = 5;
        std::vector<float> logits;
        for (int b = 0; b < B; ++b) {
            auto row = random_logits(V, V * 10 + b);
            logits.insert(logits.end(), row.begin(), row.end());
        }
        DeviceBuffer<float> d(logits);
        DeviceBuffer<int> out(B);
        launch_argmax(d.get(), B, V, out.get());
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = out.download();
        for (int b = 0; b < B; ++b)
            EXPECT_EQ(got[b], argmax_cpu(&logits[(size_t)b * V], V)) << "V=" << V << " row " << b;
    }
}

TEST(Argmax, TiesEdgesAndInfinities) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const int V = 50257;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<std::vector<float>> rows(5, std::vector<float>(V, -100.f));
    rows[0][V - 1] = 1.f;                                // max at the last index
    rows[1][0] = 1.f;                                    // max at index 0
    for (int i : {40000, 777, 30000}) rows[2][i] = 7.f;  // tie: lowest index wins (777)
    rows[3].assign(V, -inf);                             // all -inf -> 0, like torch
    rows[4][123] = inf;                                  // +inf wins
    std::vector<float> flat;
    for (auto& r : rows) flat.insert(flat.end(), r.begin(), r.end());
    DeviceBuffer<float> d(flat);
    DeviceBuffer<int> out(5);
    launch_argmax(d.get(), 5, V, out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(out.download(), (std::vector<int>{V - 1, 0, 777, 0, 123}));
}

TEST(Argmax, RejectsEmptyVocab) {
    EXPECT_THROW(launch_argmax(nullptr, 1, 0, nullptr), std::invalid_argument);
}

// ---- gather -------------------------------------------------------------------------------------

TEST(GatherRows, CopiesTheChosenRows) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const int rows = 10, C = 768;
    std::vector<float> src((size_t)rows * C);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (float)(i % 1000) * 0.5f;
    const std::vector<int> idx = {9, 0, 4, 4};
    DeviceBuffer<half> dsrc(to_half(src)), ddst(idx.size() * C);
    DeviceBuffer<int> didx(idx);
    launch_gather_rows(dsrc.get(), didx.get(), ddst.get(), (int)idx.size(), C);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = to_float(ddst.download());
    for (size_t b = 0; b < idx.size(); ++b)
        for (int c = 0; c < C; ++c)
            ASSERT_EQ(got[b * C + c], src[(size_t)idx[b] * C + c]) << b << "," << c;
}
