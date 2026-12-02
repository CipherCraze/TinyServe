// LayerNorm: out = (x - mean) / sqrt(var + eps) * gamma + beta, per row   (plan §9.2)
//
// One warp (32 threads) per row. With C = 768 each lane owns 24 values, which it keeps in
// registers so x is read from memory only once. Statistics are computed in FP32 with the
// two-pass method (mean first, then variance of x - mean), which is numerically stable.
//
// residual_bias_layernorm (Day 4) fuses three steps that follow every attention/MLP GEMM:
//     x      = x + delta + bias        (residual add, updated in place)
//     ln_out = LayerNorm(x)            (input of the next GEMM)
// Fusing saves one full read + write of the residual stream and two kernel launches.

#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

namespace {
constexpr int kMaxPerLane = 32;  // supports C up to 32 * 32 = 1024
constexpr int kRowsPerBlock = 8;
}  // namespace

__global__ void layernorm_kernel(const half* __restrict__ x, const half* __restrict__ gamma,
                                 const half* __restrict__ beta, half* __restrict__ out, int rows,
                                 int C, float eps) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;  // whole warp exits together: row is the same for all 32 lanes
    const half* xr = x + (size_t)row * C;

    // Pass 1: load into registers and sum.
    float v[kMaxPerLane];
    float sum = 0.f;
    int n = 0;
    for (int i = lane; i < C; i += 32, ++n) {
        v[n] = __half2float(xr[i]);
        sum += v[n];
    }
    const float mean = warp_reduce_sum(sum) / C;

    // Pass 2: variance from the register-resident values.
    float var = 0.f;
    for (int k = 0; k < n; ++k) {
        float d = v[k] - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(warp_reduce_sum(var) / C + eps);

    // Pass 3: normalize, scale, shift.
    half* orow = out + (size_t)row * C;
    n = 0;
    for (int i = lane; i < C; i += 32, ++n)
        orow[i] =
            __float2half((v[n] - mean) * rstd * __half2float(gamma[i]) + __half2float(beta[i]));
}

void launch_layernorm(const half* x, const half* gamma, const half* beta, half* out, int rows,
                      int C, float eps, cudaStream_t stream) {
    if (C > 32 * kMaxPerLane) throw std::invalid_argument("layernorm: C must be <= 1024");
    if (rows == 0) return;
    layernorm_kernel<<<ceil_div(rows, kRowsPerBlock), 32 * kRowsPerBlock, 0, stream>>>(
        x, gamma, beta, out, rows, C, eps);
    KERNEL_CHECK();
}

__global__ void residual_bias_layernorm_kernel(
    half* __restrict__ x_inout, const half* __restrict__ delta, const half* __restrict__ bias,
    const half* __restrict__ gamma, const half* __restrict__ beta, half* __restrict__ ln_out,
    int rows, int C, float eps) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    half* xr = x_inout + (size_t)row * C;
    const half* dr = delta + (size_t)row * C;

    // Pass 1: update the residual stream, keep the new values in registers, accumulate the sum.
    float v[kMaxPerLane];
    float sum = 0.f;
    int n = 0;
    for (int i = lane; i < C; i += 32, ++n) {
        float val = __half2float(xr[i]) + __half2float(dr[i]) + __half2float(bias[i]);
        v[n] = val;
        sum += val;
        xr[i] = __float2half(val);
    }
    const float mean = warp_reduce_sum(sum) / C;

    // Pass 2: variance (two-pass, numerically stable).
    float var = 0.f;
    for (int k = 0; k < n; ++k) {
        float d = v[k] - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(warp_reduce_sum(var) / C + eps);

    // Pass 3: normalize.
    half* orow = ln_out + (size_t)row * C;
    n = 0;
    for (int i = lane; i < C; i += 32, ++n)
        orow[i] =
            __float2half((v[n] - mean) * rstd * __half2float(gamma[i]) + __half2float(beta[i]));
}

void launch_residual_bias_layernorm(half* x_inout, const half* delta, const half* bias,
                                    const half* gamma, const half* beta, half* ln_out, int rows,
                                    int C, float eps, cudaStream_t stream) {
    if (C > 32 * kMaxPerLane)
        throw std::invalid_argument("residual_bias_layernorm: C must be <= 1024");
    if (rows == 0) return;
    residual_bias_layernorm_kernel<<<ceil_div(rows, kRowsPerBlock), 32 * kRowsPerBlock, 0,
                                     stream>>>(x_inout, delta, bias, gamma, beta, ln_out, rows, C,
                                               eps);
    KERNEL_CHECK();
}
