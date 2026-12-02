// Elementwise kernels that run right after a GEMM (plan §9.3).
//
//   bias_add:  x[r, c] += b[c]
//   bias_gelu: x[r, c]  = GELU(x[r, c] + b[c])    (tanh approximation, HF's "gelu_new")
//
// Both work on pairs of FP16 values (half2) and do the math in FP32. C must be even.

#include <stdexcept>
#include <string>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

__device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608f;  // sqrt(2/pi)
    const float k1 = 0.044715f;
    return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}

__global__ void bias_add_kernel(half2* __restrict__ x, const half2* __restrict__ b, int rows,
                                int C2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * C2) return;
    float2 v = __half22float2(x[idx]);
    float2 bb = __half22float2(b[idx % C2]);
    x[idx] = __floats2half2_rn(v.x + bb.x, v.y + bb.y);
}

__global__ void bias_gelu_kernel(half2* __restrict__ x, const half2* __restrict__ b, int rows,
                                 int C2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * C2) return;
    float2 v = __half22float2(x[idx]);
    float2 bb = __half22float2(b[idx % C2]);
    x[idx] = __floats2half2_rn(gelu_tanh(v.x + bb.x), gelu_tanh(v.y + bb.y));
}

namespace {
constexpr int kThreads = 256;
void check_even(int C, const char* who) {
    if (C % 2 != 0) throw std::invalid_argument(std::string(who) + ": C must be even");
}
}  // namespace

void launch_bias_add(half* x, const half* b, int rows, int C, cudaStream_t stream) {
    check_even(C, "bias_add");
    if (rows == 0) return;
    const int C2 = C / 2;
    bias_add_kernel<<<ceil_div(rows * C2, kThreads), kThreads, 0, stream>>>(
        reinterpret_cast<half2*>(x), reinterpret_cast<const half2*>(b), rows, C2);
    KERNEL_CHECK();
}

void launch_bias_gelu(half* x, const half* b, int rows, int C, cudaStream_t stream) {
    check_even(C, "bias_gelu");
    if (rows == 0) return;
    const int C2 = C / 2;
    bias_gelu_kernel<<<ceil_div(rows * C2, kThreads), kThreads, 0, stream>>>(
        reinterpret_cast<half2*>(x), reinterpret_cast<const half2*>(b), rows, C2);
    KERNEL_CHECK();
}
