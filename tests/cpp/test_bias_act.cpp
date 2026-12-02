// Day 4: bias_add and bias_gelu vs CPU references (plan §9.3).

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "test_utils.h"
#include "tinyserve/kernels.h"

using namespace testutil;

namespace {

// HF's "gelu_new": 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
double gelu_tanh_cpu(double x) {
    const double k0 = 0.7978845608028654;  // sqrt(2/pi)
    const double k1 = 0.044715;
    return 0.5 * x * (1.0 + std::tanh(k0 * (x + k1 * x * x * x)));
}

struct Data {
    std::vector<float> x, b;
};

Data make_random_data(int rows, int C, float x_scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    Data d{std::vector<float>((size_t)rows * C), std::vector<float>(C)};
    for (auto& v : d.x) v = x_scale * nd(rng);
    for (auto& v : d.b) v = 0.5f * nd(rng);
    d.x = round_to_half(d.x);
    d.b = round_to_half(d.b);
    return d;
}

}  // namespace

TEST(BiasAct, BiasAddMatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int rows : {1, 5, 64})
        for (int C : {2, 6, 768, 3072}) {
            Data d = make_random_data(rows, C, 2.f, rows * 31 + C);
            DeviceBuffer<half> dx(to_half(d.x)), db(to_half(d.b));
            launch_bias_add(dx.get(), db.get(), rows, C);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got = to_float(dx.download());
            for (size_t i = 0; i < got.size(); ++i) {
                double ref = (double)d.x[i] + d.b[i % C];
                ASSERT_NEAR(got[i], ref, 1e-3 * std::fabs(ref) + 1e-6)
                    << "rows=" << rows << " C=" << C << " i=" << i;
            }
        }
}

TEST(BiasAct, BiasGeluMatchesCpu) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int rows : {1, 5, 64})
        for (int C : {2, 6, 768, 3072}) {
            Data d = make_random_data(rows, C, 3.f, rows * 17 + C);
            DeviceBuffer<half> dx(to_half(d.x)), db(to_half(d.b));
            launch_bias_gelu(dx.get(), db.get(), rows, C);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got = to_float(dx.download());
            for (size_t i = 0; i < got.size(); ++i) {
                double ref = gelu_tanh_cpu((double)d.x[i] + d.b[i % C]);
                // FP16 output rounding plus --use_fast_math's approximate tanh.
                ASSERT_NEAR(got[i], ref, 2e-3 * std::fabs(ref) + 1e-3)
                    << "rows=" << rows << " C=" << C << " i=" << i;
            }
        }
}

// Known GELU values, including the far tails where tanh saturates.
TEST(BiasAct, GeluSpecialValues) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    std::vector<float> x = {0.f, 1.f, -1.f, 3.f, -3.f, 10.f, -10.f, 0.5f};
    std::vector<float> b(x.size(), 0.f);
    DeviceBuffer<half> dx(to_half(x)), db(to_half(b));
    launch_bias_gelu(dx.get(), db.get(), 1, (int)x.size());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = to_float(dx.download());
    EXPECT_EQ(got[0], 0.f);              // GELU(0) = 0
    EXPECT_NEAR(got[1], 0.8412, 2e-3);   // GELU(1) ≈ 0.8412
    EXPECT_NEAR(got[2], -0.1588, 2e-3);  // GELU(-1) ≈ -0.1588
    EXPECT_NEAR(got[5], 10.f, 1e-2);     // large positive: identity
    EXPECT_NEAR(got[6], 0.f, 1e-3);      // large negative: zero
    for (size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(got[i], gelu_tanh_cpu(x[i]), 2e-3) << i;
}

TEST(BiasAct, RejectsOddWidth) {
    EXPECT_THROW(launch_bias_add(nullptr, nullptr, 1, 7), std::invalid_argument);
    EXPECT_THROW(launch_bias_gelu(nullptr, nullptr, 1, 7), std::invalid_argument);
}
