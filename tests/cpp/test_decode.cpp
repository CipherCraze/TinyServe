// Day 9: the decode path. BatchPlan building/validation (CPU only) and the decode attention
// kernel (plan §9.7) vs a CPU reference.
//
// As in test_kv_cache.cpp, every cache entry that must NOT be read is NaN: one stray read of a
// position >= seq_len (or of another slot) would turn the output into NaN.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "test_utils.h"
#include "tinyserve/batch_plan.h"
#include "tinyserve/kernels.h"

using namespace testutil;

// ---- BatchPlan (CPU only; runs in CI) ----------------------------------------------------------

TEST(BatchPlan, BuildsPrefillAndDecode) {
    BatchPlan p = BatchPlan::prefill(2, 5, {10, 11, 12});
    EXPECT_TRUE(p.is_prefill);
    EXPECT_EQ(p.positions, (std::vector<int32_t>{5, 6, 7}));
    ASSERT_EQ(p.num_seqs(), 1);
    EXPECT_EQ(p.seqs[0].slot, 2);
    EXPECT_EQ(p.seqs[0].start_pos, 5);
    EXPECT_EQ(p.seqs[0].num_tokens, 3);
    EXPECT_NO_THROW(validate_plan(p, 8, 4, 100));

    BatchPlan d = BatchPlan::decode({{3, 9, 42}, {0, 0, 7}});
    EXPECT_FALSE(d.is_prefill);
    EXPECT_EQ(d.token_ids, (std::vector<int32_t>{42, 7}));
    EXPECT_EQ(d.positions, (std::vector<int32_t>{9, 0}));
    ASSERT_EQ(d.num_seqs(), 2);
    EXPECT_EQ(d.seqs[1].token_offset, 1);
    EXPECT_NO_THROW(validate_plan(d, 10, 4, 100));
}

TEST(BatchPlan, RejectsPlansThatDoNotFit) {
    const int max_seq = 8, slots = 4, V = 100;
    EXPECT_THROW(validate_plan(BatchPlan::prefill(4, 0, {1}), max_seq, slots, V),
                 std::invalid_argument);  // no slot 4
    EXPECT_THROW(validate_plan(BatchPlan::prefill(0, 6, {1, 2, 3}), max_seq, slots, V),
                 std::invalid_argument);  // positions 6..8, but max_seq is 8
    EXPECT_THROW(validate_plan(BatchPlan::decode({{0, 8, 1}}), max_seq, slots, V),
                 std::invalid_argument);  // position 8
    EXPECT_THROW(validate_plan(BatchPlan::prefill(0, 0, {1, 100}), max_seq, slots, V),
                 std::invalid_argument);  // token 100 >= V
    EXPECT_THROW(validate_plan(BatchPlan::prefill(0, -1, {1}), max_seq, slots, V),
                 std::invalid_argument);
}

TEST(BatchPlan, RejectsInconsistentPlans) {
    const int max_seq = 8, slots = 4, V = 100;
    EXPECT_THROW(validate_plan(BatchPlan::prefill(0, 0, {}), max_seq, slots, V),
                 std::invalid_argument);  // no tokens
    EXPECT_THROW(validate_plan(BatchPlan::decode({}), max_seq, slots, V), std::invalid_argument);
    EXPECT_THROW(validate_plan(BatchPlan::decode({{1, 2, 5}, {1, 3, 6}}), max_seq, slots, V),
                 std::invalid_argument);  // the same slot twice in one step

    BatchPlan p = BatchPlan::prefill(0, 0, {1, 2, 3});
    p.positions[1] = 5;  // not consecutive
    EXPECT_THROW(validate_plan(p, max_seq, slots, V), std::invalid_argument);

    BatchPlan two = BatchPlan::decode({{0, 1, 5}, {1, 1, 6}});
    two.is_prefill = true;  // prefill takes one sequence (until Day 15)
    EXPECT_THROW(validate_plan(two, max_seq, slots, V), std::invalid_argument);

    BatchPlan d = BatchPlan::decode({{0, 1, 5}});
    d.seqs[0].num_tokens = 2;  // more tokens than token_ids has / decode is 1 token
    EXPECT_THROW(validate_plan(d, max_seq, slots, V), std::invalid_argument);
    d = BatchPlan::decode({{0, 1, 5}});
    d.token_ids.push_back(6);  // a token that belongs to no sequence
    d.positions.push_back(2);
    EXPECT_THROW(validate_plan(d, max_seq, slots, V), std::invalid_argument);
}

// ---- decode attention
// ----------------------------------------------------------------------------

namespace {

struct DecodeCase {
    int slot, len;
};

std::vector<float> random_vec(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return round_to_half(v);
}

// Runs decode attention for several sequences at once and compares each with a CPU reference in
// double. The cache has `S` slots of `MS` positions, NaN everywhere no sequence has written.
void check_decode(const std::vector<DecodeCase>& cases, int S, int MS, int H, int D,
                  unsigned seed) {
    const int B = static_cast<int>(cases.size());
    std::mt19937 rng(seed);
    auto q = random_vec((size_t)B * H * D, 2.f / std::sqrt((float)D), rng);
    const size_t cache_n = (size_t)S * H * MS * D;
    std::vector<float> kf(cache_n, NAN), vf(cache_n, NAN);
    for (const auto& c : cases) {
        auto k = random_vec((size_t)H * c.len * D, 1.f, rng);
        auto v = random_vec((size_t)H * c.len * D, 1.f, rng);
        for (int h = 0; h < H; ++h)  // slot rows are [H][MS][D]; fill positions 0 .. len-1
            for (int j = 0; j < c.len; ++j)
                for (int d = 0; d < D; ++d) {
                    const size_t dst = (((size_t)c.slot * H + h) * MS + j) * D + d;
                    kf[dst] = k[((size_t)h * c.len + j) * D + d];
                    vf[dst] = v[((size_t)h * c.len + j) * D + d];
                }
    }
    std::vector<int> slot, len;
    for (const auto& c : cases) slot.push_back(c.slot), len.push_back(c.len);

    DeviceBuffer<half> dq(to_half(q)), dk(to_half(kf)), dv(to_half(vf)), dout((size_t)B * H * D);
    DeviceBuffer<int> dslot(slot), dlen(len);
    launch_decode_attention(dq.get(), dk.get(), dv.get(), dout.get(), dslot.get(), dlen.get(), B, H,
                            D, MS);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = to_float(dout.download());

    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            const float* qv = &q[((size_t)b * H + h) * D];
            const size_t base = ((size_t)slot[b] * H + h) * MS * D;
            std::vector<double> p(len[b]);
            double m = -INFINITY, sum = 0;
            for (int j = 0; j < len[b]; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)qv[d] * kf[base + (size_t)j * D + d];
                m = std::fmax(m, p[j] = s);
            }
            for (int j = 0; j < len[b]; ++j) sum += (p[j] = std::exp(p[j] - m));
            for (int d = 0; d < D; ++d) {
                double ref = 0;
                for (int j = 0; j < len[b]; ++j) ref += p[j] / sum * vf[base + (size_t)j * D + d];
                const float g = got[((size_t)b * H + h) * D + d];
                ASSERT_NEAR(g, ref, 2e-3 * std::fabs(ref) + 2e-3)
                    << "seq " << b << " (slot " << slot[b] << ", len " << len[b] << ") head " << h
                    << " dim " << d;
            }
        }
}

}  // namespace

// The plan's Day 9 lengths (around the 32-wide warp and 128-thread block edges, and near the
// 1024 limit), GPT-2's 12 heads x 64 dims, one sequence at a time in slot 1 of 2.
TEST(DecodeAttention, MatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int T : {1, 31, 32, 33, 500, 1023, 1024}) {
        SCOPED_TRACE("T=" + std::to_string(T));
        check_decode({{1, T}}, 2, 1024, 12, 64, 1000 + T);
    }
}

// Several sequences of different lengths in one launch, in shuffled slots (what batched decode
// on Day 20 will do).
TEST(DecodeAttention, BatchOfDifferentLengths) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    check_decode({{3, 1}, {0, 77}, {2, 1024}, {1, 300}, {5, 129}}, 6, 1024, 12, 64, 7);
}

// Small head dims, including ones that do not divide the 128 threads evenly.
TEST(DecodeAttention, OtherHeadDims) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    check_decode({{0, 5}, {1, 16}}, 2, 16, 2, 8, 3);
    check_decode({{1, 40}}, 2, 64, 3, 48, 4);
    check_decode({{0, 200}}, 1, 256, 1, 128, 5);
}

TEST(DecodeAttention, RejectsUnsupportedShapes) {  // throws before launching: also runs in CI
    EXPECT_THROW(launch_decode_attention(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1,
                                         12, 256, 1024),
                 std::invalid_argument);  // head_dim > 128
    EXPECT_THROW(launch_decode_attention(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1,
                                         12, 64, 100000),
                 std::invalid_argument);  // scores would not fit in shared memory
}
