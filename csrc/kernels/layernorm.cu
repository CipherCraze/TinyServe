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
//
// Two versions of each kernel (Day 10):
//   - fast: C is a template parameter (256, 512, 768, 1024) and every access is a 16-byte load
//     or store of 8 halves. Lane l of the warp handles halves [8l, 8l+8), then [256 + 8l, ...),
//     so one warp instruction moves 512 contiguous bytes. With C known at compile time all loops
//     unroll and the per-lane values really stay in registers. Measured: 35% → ~100% of copy
//     bandwidth (results/bench_kernels.md).
//   - generic: any C <= 1024, one half per access. Used for other widths and if a pointer is not
//     16-byte aligned (the model's buffers always are).

#include <cstdint>
#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

namespace {
constexpr int kMaxPerLane = 32;  // generic version: C up to 32 * 32 = 1024
constexpr int kRowsPerBlock = 8;
constexpr int kVec = 8;  // halves per 16-byte vector

// 8 halves <-> 8 floats through one 16-byte memory access.
__device__ __forceinline__ void load8(const half* p, float* f) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 v = __half22float2(h[e]);
        f[2 * e] = v.x;
        f[2 * e + 1] = v.y;
    }
}

__device__ __forceinline__ void store8(half* p, const float* f) {
    uint4 raw;
    half2* h = reinterpret_cast<half2*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
    *reinterpret_cast<uint4*>(p) = raw;
}

bool aligned16(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// Shared by both fast kernels: given the row's values v (kN per lane, kVec-sized chunks at
// column k*256 + lane*8), normalize and write ln_out.
template <int C>
__device__ __forceinline__ void normalize_store(const float* v, float sum, const half* gamma,
                                                const half* beta, half* orow, int lane, float eps) {
    constexpr int kChunks = C / (32 * kVec), kN = kChunks * kVec;
    const float mean = warp_reduce_sum(sum) / C;
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < kN; ++i) {
        const float d = v[i] - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(warp_reduce_sum(var) / C + eps);
#pragma unroll
    for (int k = 0; k < kChunks; ++k) {
        const int col = (k * 32 + lane) * kVec;
        float g[kVec], b[kVec], o[kVec];
        load8(gamma + col, g);
        load8(beta + col, b);
#pragma unroll
        for (int e = 0; e < kVec; ++e) o[e] = (v[k * kVec + e] - mean) * rstd * g[e] + b[e];
        store8(orow + col, o);
    }
}

}  // namespace

// ---- plain LayerNorm --------------------------------------------------------------------------

template <int C>
__global__ void __launch_bounds__(32 * kRowsPerBlock)
    layernorm_vec_kernel(const half* __restrict__ x, const half* __restrict__ gamma,
                         const half* __restrict__ beta, half* __restrict__ out, int rows,
                         float eps) {
    static_assert(C % (32 * kVec) == 0, "fast LayerNorm needs C to be a multiple of 256");
    constexpr int kChunks = C / (32 * kVec);
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;  // whole warp exits together
    const half* xr = x + (size_t)row * C;
    float v[kChunks * kVec];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kChunks; ++k) {
        load8(xr + (k * 32 + lane) * kVec, v + k * kVec);
#pragma unroll
        for (int e = 0; e < kVec; ++e) sum += v[k * kVec + e];
    }
    normalize_store<C>(v, sum, gamma, beta, out + (size_t)row * C, lane, eps);
}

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
    const dim3 grid(ceil_div(rows, kRowsPerBlock)), block(32 * kRowsPerBlock);
    const bool vec = aligned16(x) && aligned16(gamma) && aligned16(beta) && aligned16(out);
#define TS_LN_CASE(CC)                                                                        \
    case CC:                                                                                  \
        layernorm_vec_kernel<CC><<<grid, block, 0, stream>>>(x, gamma, beta, out, rows, eps); \
        break;
    if (vec && C % 256 == 0) {
        switch (C) {
            TS_LN_CASE(256)
            TS_LN_CASE(512)
            TS_LN_CASE(768)
            TS_LN_CASE(1024)
        }
    } else {
        layernorm_kernel<<<grid, block, 0, stream>>>(x, gamma, beta, out, rows, C, eps);
    }
#undef TS_LN_CASE
    KERNEL_CHECK();
}

// ---- fused residual + bias + LayerNorm --------------------------------------------------------

template <int C>
__global__ void __launch_bounds__(32 * kRowsPerBlock)
    residual_bias_layernorm_vec_kernel(half* __restrict__ x_inout, const half* __restrict__ delta,
                                       const half* __restrict__ bias,
                                       const half* __restrict__ gamma,
                                       const half* __restrict__ beta, half* __restrict__ ln_out,
                                       int rows, float eps) {
    static_assert(C % (32 * kVec) == 0, "fast LayerNorm needs C to be a multiple of 256");
    constexpr int kChunks = C / (32 * kVec);
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    half* xr = x_inout + (size_t)row * C;
    const half* dr = delta + (size_t)row * C;
    // Pass 1: update the residual stream (rounded to FP16 in memory, kept in FP32 in registers
    // exactly like the generic kernel), accumulate the sum.
    float v[kChunks * kVec];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kChunks; ++k) {
        const int col = (k * 32 + lane) * kVec;
        float xv[kVec], dv[kVec], bv[kVec];
        load8(xr + col, xv);
        load8(dr + col, dv);
        load8(bias + col, bv);
#pragma unroll
        for (int e = 0; e < kVec; ++e) {
            const float val = xv[e] + dv[e] + bv[e];
            v[k * kVec + e] = val;
            sum += val;
        }
        store8(xr + col, v + k * kVec);
    }
    normalize_store<C>(v, sum, gamma, beta, ln_out + (size_t)row * C, lane, eps);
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
    const dim3 grid(ceil_div(rows, kRowsPerBlock)), block(32 * kRowsPerBlock);
    const bool vec = aligned16(x_inout) && aligned16(delta) && aligned16(bias) &&
                     aligned16(gamma) && aligned16(beta) && aligned16(ln_out);
#define TS_RLN_CASE(CC)                                                                         \
    case CC:                                                                                    \
        residual_bias_layernorm_vec_kernel<CC>                                                  \
            <<<grid, block, 0, stream>>>(x_inout, delta, bias, gamma, beta, ln_out, rows, eps); \
        break;
    if (vec && C % 256 == 0) {
        switch (C) {
            TS_RLN_CASE(256)
            TS_RLN_CASE(512)
            TS_RLN_CASE(768)
            TS_RLN_CASE(1024)
        }
    } else {
        residual_bias_layernorm_kernel<<<grid, block, 0, stream>>>(x_inout, delta, bias, gamma,
                                                                   beta, ln_out, rows, C, eps);
    }
#undef TS_RLN_CASE
    KERNEL_CHECK();
}
