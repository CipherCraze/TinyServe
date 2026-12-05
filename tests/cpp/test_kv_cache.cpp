// Day 8: the KV cache (plan §10). SlotAllocator (CPU only), KVCache layout, the cache-writing QKV
// split, and naive attention reading keys/values from the cache.
//
// The GPU tests fill every cache entry that should NOT be read with NaN. If a kernel ever read
// a stale or unwritten position, the NaN would spread into its output and the test would fail.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "test_utils.h"
#include "tinyserve/kernels.h"
#include "tinyserve/kv_cache.h"

using namespace testutil;

namespace {

std::vector<float> random_vec(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return round_to_half(v);
}

// Flat index into one layer of the cache, layout [slot][H][max_seq][D].
size_t cache_index(int slot, int h, int pos, int d, int H, int max_seq, int D) {
    return (((size_t)slot * H + h) * max_seq + pos) * D + d;
}

}  // namespace

// ---- SlotAllocator (CPU only; runs in CI) ------------------------------------------------------

TEST(SlotAllocator, HandsOutEverySlotOnceThenRunsOut) {
    SlotAllocator a(4);
    EXPECT_EQ(a.capacity(), 4);
    EXPECT_EQ(a.free_count(), 4);
    std::set<int> got;
    for (int i = 0; i < 4; ++i) {
        auto s = a.acquire();
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(*s, i);  // lowest free slot first
        got.insert(*s);
    }
    EXPECT_EQ(got.size(), 4u);
    EXPECT_EQ(a.free_count(), 0);
    EXPECT_FALSE(a.acquire().has_value());
}

TEST(SlotAllocator, ReleasedSlotIsReused) {
    SlotAllocator a(3);
    a.acquire();
    auto s1 = a.acquire();
    a.acquire();
    a.release(*s1);
    EXPECT_EQ(a.free_count(), 1);
    EXPECT_EQ(a.acquire(), s1);
    EXPECT_FALSE(a.acquire().has_value());
}

TEST(SlotAllocator, RejectsDoubleRelease) {
    SlotAllocator a(2);
    auto s = a.acquire();
    a.release(*s);
    EXPECT_THROW(a.release(*s), std::invalid_argument);
    EXPECT_THROW(a.release(1), std::invalid_argument);  // never acquired
    EXPECT_EQ(a.free_count(), 2);
}

TEST(SlotAllocator, RejectsBadSlotsAndSizes) {
    SlotAllocator a(2);
    EXPECT_THROW(a.release(-1), std::invalid_argument);
    EXPECT_THROW(a.release(2), std::invalid_argument);
    EXPECT_THROW(SlotAllocator(0), std::invalid_argument);
}

// ---- KVCache ------------------------------------------------------------------------------------

TEST(KVCache, RejectsBadShape) {  // throws before any CUDA call, so it also runs in CI
    EXPECT_THROW(KVCache(0, 1, 1, 1, 1), std::invalid_argument);
    EXPECT_THROW(KVCache(1, 0, 1, 1, 1), std::invalid_argument);
    EXPECT_THROW(KVCache(1, 1, 1, -5, 1), std::invalid_argument);
}

TEST(KVCache, SizeAndLayerPointers) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    // GPT-2 small: 36 KB per token, so 2 slots x 1024 positions = 72 MB.
    EXPECT_EQ(KVCache::bytes_for(12, 1, 12, 1, 64), 36864u);
    KVCache kv(12, 2, 12, 1024, 64);
    EXPECT_EQ(kv.bytes(), 2u * 12 * 2 * 12 * 1024 * 64 * 2);
    EXPECT_EQ(kv.bytes(), KVCache::bytes_for(12, 2, 12, 1024, 64));
    const size_t per = 2u * 12 * 1024 * 64;  // halves in one layer's k (or v)
    for (int l = 0; l < 12; ++l) {
        EXPECT_EQ(kv.k(l), kv.k(0) + 2 * l * per) << l;
        EXPECT_EQ(kv.v(l), kv.k(l) + per) << l;
    }
    // The whole allocation is usable: write the last byte of the last layer's v.
    CUDA_CHECK(cudaMemset(kv.v(11) + per - 1, 0, sizeof(half)));
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ---- split_qkv_cache ---------------------------------------------------------------------------

// Five tokens from three different sequences (slots) at assorted positions: q must match the
// Day 5 kernel, k/v must land exactly at (slot, head, pos) and nothing else may change.
TEST(SplitQKVCache, WritesQAndCacheAtSlotAndPosition) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const int N = 5, H = 3, D = 4, C = H * D, S = 3, MS = 8;
    const float scale = 0.5f;
    const std::vector<int> slot = {0, 2, 2, 1, 0}, pos = {0, 3, 4, 7, 1};
    std::mt19937 rng(11);
    auto qkv = random_vec((size_t)N * 3 * C, 1.f, rng);
    auto b = random_vec(3 * C, 1.f, rng);

    const size_t cache_n = (size_t)S * H * MS * D;
    const std::vector<half> sentinel(cache_n, __float2half(1234.f));
    DeviceBuffer<half> dqkv(to_half(qkv)), db(to_half(b)), dq(N * C), kc(sentinel), vc(sentinel);
    DeviceBuffer<int> dslot(slot), dpos(pos);
    launch_split_qkv_cache(dqkv.get(), db.get(), dq.get(), kc.get(), vc.get(), dslot.get(),
                           dpos.get(), N, H, D, MS, scale);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto q = to_float(dq.download()), k = to_float(kc.download()), v = to_float(vc.download());

    std::vector<float> k_ref(cache_n, 1234.f), v_ref(cache_n, 1234.f);
    for (int t = 0; t < N; ++t)
        for (int c = 0; c < C; ++c) {
            const float* row = &qkv[(size_t)t * 3 * C];
            EXPECT_NEAR(q[(size_t)t * C + c], (row[c] + b[c]) * scale, 2e-3) << t << "," << c;
            const size_t ci = cache_index(slot[t], c / D, pos[t], c % D, H, MS, D);
            k_ref[ci] = row[C + c] + b[C + c];
            v_ref[ci] = row[2 * C + c] + b[2 * C + c];
        }
    for (size_t i = 0; i < cache_n; ++i) {
        ASSERT_NEAR(k[i], k_ref[i], 2e-3) << "k cache index " << i;
        ASSERT_NEAR(v[i], v_ref[i], 2e-3) << "v cache index " << i;
    }
}

// ---- naive attention from the cache -----------------------------------------------------------

namespace {

// CPU reference in double: T queries at positions start..start+T-1 attend to keys 0..start+i.
// k, v: [Tk, H, D] (plain layout).
std::vector<double> attention_cpu(const std::vector<float>& q, const std::vector<float>& k,
                                  const std::vector<float>& v, int start, int T, int H, int D) {
    std::vector<double> out((size_t)T * H * D, 0.0);
    std::vector<double> p(start + T);
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < T; ++i) {
            const int last = start + i;
            double m = -INFINITY;
            for (int j = 0; j <= last; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d)
                    s += (double)q[((size_t)i * H + h) * D + d] * k[((size_t)j * H + h) * D + d];
                m = std::fmax(m, p[j] = s);
            }
            double sum = 0;
            for (int j = 0; j <= last; ++j) sum += (p[j] = std::exp(p[j] - m));
            for (int j = 0; j <= last; ++j)
                for (int d = 0; d < D; ++d)
                    out[((size_t)i * H + h) * D + d] += p[j] / sum * v[((size_t)j * H + h) * D + d];
        }
    return out;
}

// Puts a sequence of start+T keys/values into `slot` of a NaN-filled cache, runs the T queries,
// compares with the CPU.
void check_cache_attention(int start, int T, int slot, int S, int MS, int H, int D) {
    const int Tk = start + T;
    std::mt19937 rng(start * 131 + T * 7 + slot);
    auto q = random_vec((size_t)T * H * D, 2.f / std::sqrt((float)D), rng);
    auto k = random_vec((size_t)Tk * H * D, 1.f, rng);
    auto v = random_vec((size_t)Tk * H * D, 1.f, rng);

    const size_t cache_n = (size_t)S * H * MS * D;
    std::vector<half> kc(cache_n, __float2half(NAN)), vc(cache_n, __float2half(NAN));
    for (int j = 0; j < Tk; ++j)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                const size_t src = ((size_t)j * H + h) * D + d;
                kc[cache_index(slot, h, j, d, H, MS, D)] = __float2half(k[src]);
                vc[cache_index(slot, h, j, d, H, MS, D)] = __float2half(v[src]);
            }
    DeviceBuffer<half> dq(to_half(q)), dk(kc), dv(vc), dout((size_t)T * H * D);
    DeviceBuffer<float> scores((size_t)H * T * Tk);
    launch_attention_naive_cache(dq.get(), dk.get(), dv.get(), dout.get(), scores.get(), slot,
                                 start, T, H, D, MS);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto got = to_float(dout.download());
    auto ref = attention_cpu(q, k, v, start, T, H, D);
    for (size_t i = 0; i < got.size(); ++i)
        ASSERT_NEAR(got[i], ref[i], 2e-3 * std::fabs(ref[i]) + 2e-3)
            << "start=" << start << " T=" << T << " slot=" << slot << " query " << i / (H * D)
            << " head " << (i / D) % H << " dim " << i % D;
}

}  // namespace

// Whole prompts (start = 0), in a slot other than 0, GPT-2's 12 heads x 64 dims.
TEST(AttentionNaiveCache, PrefillMatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int T : {1, 5, 31, 32, 33, 64, 100}) check_cache_attention(0, T, 1, 3, 128, 12, 64);
}

// Continuing a sequence: queries after `start` cached tokens (chunked prefill; T = 1 is exactly
// what a decode step will be on Day 9), including the very last position of the slot.
TEST(AttentionNaiveCache, ContinuationMatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    check_cache_attention(40, 25, 2, 3, 128, 12, 64);
    check_cache_attention(40, 1, 0, 3, 128, 12, 64);
    check_cache_attention(127, 1, 2, 3, 128, 12, 64);
    check_cache_attention(3, 4, 1, 2, 9, 2, 8);  // tiny shapes: no hard-coded 12 or 64
}

// With start = 0 and the cache layout, results must be bit-identical to the Day 5 kernel on the
// plain [T, H, D] layout: same arithmetic, only the addresses differ.
TEST(AttentionNaiveCache, BitIdenticalToPlainLayout) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    const int T = 37, H = 12, D = 64, S = 2, MS = 64, slot = 1;
    std::mt19937 rng(5);
    auto q = random_vec((size_t)T * H * D, 0.25f, rng);
    auto k = random_vec((size_t)T * H * D, 1.f, rng);
    auto v = random_vec((size_t)T * H * D, 1.f, rng);
    std::vector<half> kc((size_t)S * H * MS * D, __float2half(NAN)), vc(kc);
    for (int j = 0; j < T; ++j)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                kc[cache_index(slot, h, j, d, H, MS, D)] = __float2half(k[((j * H) + h) * D + d]);
                vc[cache_index(slot, h, j, d, H, MS, D)] = __float2half(v[((j * H) + h) * D + d]);
            }
    DeviceBuffer<half> dq(to_half(q)), dk(to_half(k)), dv(to_half(v)), dkc(kc), dvc(vc),
        out1((size_t)T * H * D), out2((size_t)T * H * D);
    DeviceBuffer<float> scores((size_t)H * T * T);
    launch_attention_naive(dq.get(), dk.get(), dv.get(), out1.get(), scores.get(), T, H, D);
    launch_attention_naive_cache(dq.get(), dkc.get(), dvc.get(), out2.get(), scores.get(), slot, 0,
                                 T, H, D, MS);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto a = out1.download(), b = out2.download();
    for (size_t i = 0; i < a.size(); ++i)
        ASSERT_EQ(std::memcmp(&a[i], &b[i], sizeof(half)), 0) << "element " << i;
}
