// Day 4: row-major cuBLAS wrappers vs a CPU matmul (plan §8.3).
// Tiny odd shapes first: a transposition bug shows up as wrong values, not just a crash.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "test_utils.h"
#include "tinyserve/gemm.h"

using namespace testutil;

namespace {

class CublasHandle {
public:
    CublasHandle() { CUBLAS_CHECK(cublasCreate(&h_)); }
    ~CublasHandle() { cublasDestroy(h_); }
    cublasHandle_t get() const { return h_; }

private:
    cublasHandle_t h_{};
};

std::vector<float> random_matrix(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return round_to_half(v);  // CPU reference sees exactly the FP16 values the GPU sees
}

// Outputs are ~N(0, 1); error comes from rounding the result to FP16 (~5e-4 relative).
void expect_close(const std::vector<float>& got, const std::vector<double>& ref, const char* what,
                  int M, int K, int N) {
    ASSERT_EQ(got.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
        ASSERT_NEAR(got[i], ref[i], 2e-3 * std::fabs(ref[i]) + 2e-3)
            << what << " M=" << M << " K=" << K << " N=" << N << " at row " << i / N << " col "
            << i % N;
}

// Y[M, out] = X[M, in] · W[in, out]
void check_xw(cublasHandle_t h, int M, int K, int N) {
    std::mt19937 rng(M * 1000003 + K * 1009 + N);
    auto X = random_matrix((size_t)M * K, 1.f, rng);
    auto W = random_matrix((size_t)K * N, 1.f / std::sqrt((float)K), rng);
    std::vector<double> ref((size_t)M * N, 0.0);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n)
                ref[(size_t)m * N + n] += (double)X[m * K + k] * W[k * N + n];

    DeviceBuffer<half> dX(to_half(X)), dW(to_half(W)), dY((size_t)M * N);
    gemm_xw(h, dX.get(), dW.get(), dY.get(), M, K, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    expect_close(to_float(dY.download()), ref, "gemm_xw", M, K, N);
}

// Y[M, N] = X[M, K] · Wtᵀ, Wt stored [N, K]
void check_x_wT(cublasHandle_t h, int M, int K, int N) {
    std::mt19937 rng(M * 7919 + K * 104729 + N);
    auto X = random_matrix((size_t)M * K, 1.f, rng);
    auto Wt = random_matrix((size_t)N * K, 1.f / std::sqrt((float)K), rng);
    std::vector<double> ref((size_t)M * N, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += (double)X[m * K + k] * Wt[(size_t)n * K + k];
            ref[(size_t)m * N + n] = acc;
        }

    DeviceBuffer<half> dX(to_half(X)), dW(to_half(Wt)), dY((size_t)M * N);
    gemm_x_wT(h, dX.get(), dW.get(), dY.get(), M, K, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    expect_close(to_float(dY.download()), ref, "gemm_x_wT", M, K, N);
}

struct Shape {
    int M, K, N;
};
// Odd, non-square, all-different dimensions: any swapped M/K/N or wrong leading dimension fails.
const Shape kOddShapes[] = {{3, 5, 7},    {1, 13, 9}, {7, 3, 5},
                            {17, 33, 65}, {2, 1, 3},  {31, 64, 17}};

}  // namespace

TEST(Gemm, XW_OddShapes) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    CublasHandle h;
    for (auto s : kOddShapes) check_xw(h.get(), s.M, s.K, s.N);
}

TEST(Gemm, XWt_OddShapes) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    CublasHandle h;
    for (auto s : kOddShapes) check_x_wT(h.get(), s.M, s.K, s.N);
}

// GPT-2's real GEMM shapes (plan §9.8) with decode (M = 1) and short-prefill row counts.
TEST(Gemm, XW_GPT2Shapes) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    CublasHandle h;
    for (int M : {1, 10}) {
        check_xw(h.get(), M, 768, 2304);  // QKV
        check_xw(h.get(), M, 768, 768);   // attention projection
        check_xw(h.get(), M, 768, 3072);  // MLP fc
        check_xw(h.get(), M, 3072, 768);  // MLP projection
    }
}

TEST(Gemm, XWt_LMHeadShape) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    CublasHandle h;
    check_x_wT(h.get(), 3, 768, 50257);  // logits = hidden · wteᵀ, V is odd
}

// FP32-output variant used by the LM head: should match the CPU result to FP32 accuracy,
// i.e. much tighter than the FP16-output version.
TEST(Gemm, XWt_Fp32OutLMHead) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    CublasHandle h;
    for (int M : {1, 3}) {
        const int K = 768, N = 50257;
        std::mt19937 rng(M + 99);
        auto X = random_matrix((size_t)M * K, 1.f, rng);
        auto Wt = random_matrix((size_t)N * K, 1.f / std::sqrt((float)K), rng);
        DeviceBuffer<half> dX(to_half(X)), dW(to_half(Wt));
        DeviceBuffer<float> dY((size_t)M * N);
        gemm_x_wT(h.get(), dX.get(), dW.get(), dY.get(), M, K, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = dY.download();
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < K; ++k) ref += (double)X[m * K + k] * Wt[(size_t)n * K + k];
                ASSERT_NEAR(got[(size_t)m * N + n], ref, 1e-4 * std::fabs(ref) + 1e-4)
                    << "M=" << M << " row " << m << " col " << n;
            }
    }
}
